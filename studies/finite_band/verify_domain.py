"""Test strict domain monotonicity and a static gain certificate on nested meshes."""
from dataclasses import replace
from scipy.sparse import bmat
from scipy.sparse.linalg import spsolve
from skfem import Basis, FacetBasis, ElementTriP1, ElementTriP2, ElementVector, BilinearForm, LinearForm, asm
from skfem.helpers import dot
from verify_field import HERE, AIR, DB, np, json, study, axi
from gap_acoustics.fem.mesh import build_mesh, Sizing


@BilinearForm
def strain(u,v,w):
    r=w.x[0]
    return 4*np.pi*r*AIR.mu*(u.grad[0,0]*v.grad[0,0]+u.grad[1,1]*v.grad[1,1]
             +u[0]*v[0]/r**2+.5*(u.grad[1,0]+u.grad[0,1])*(v.grad[1,0]+v.grad[0,1]))


@BilinearForm
def divergence(u,q,w):
    return 2*np.pi*w.x[0]*q*(u.grad[0,0]+u.grad[1,1]+u[0]/w.x[0])


@LinearForm
def flux(v,w):
    return 2*np.pi*w.x[0]*dot(w.n,v)


def index(base,target):
    lookup={tuple(p):j for j,p in enumerate(target.T.round(12))}
    return np.array([lookup[tuple(p)] for p in base.T.round(12)])


def solve(mesh,edge,length,depth):
    boundary=mesh.boundary_facets()
    ports=[mesh.facets_satisfying(lambda x:(sgn*(x[1]-z)>0)&
          (np.isclose(x[1],z+sgn*length)|np.isclose(x[0],edge)),boundaries_only=True)
          for sgn,z in [(-1,0),(1,depth)]]
    axis=mesh.facets_satisfying(lambda x:np.isclose(x[0],0),boundaries_only=True)
    walls=np.setdiff1d(boundary,np.r_[*ports,axis])
    p=Basis(mesh,ElementTriP2(),intorder=5)
    k=asm(axi._kinetic,p).tocsr()
    endpoints=[p.get_dofs(j).all() for j in ports]
    free=np.setdiff1d(np.arange(p.N),np.r_[*endpoints])
    phi=np.zeros(p.N)
    phi[endpoints[0]]=1
    phi[free]=spsolve(k[free][:,free],-(k@phi)[free])
    v=Basis(mesh,ElementVector(ElementTriP2()),intorder=5)
    pres=Basis(mesh,ElementTriP1(),intorder=5)
    a=asm(strain,v).tocsr()
    g=asm(divergence,v,pres).tocsr()
    vf=np.setdiff1d(np.arange(v.N),np.r_[v.get_dofs(walls).all(),v.get_dofs(axis).all(['u^1'])])
    forcing=-asm(flux,FacetBasis(mesh,v.elem,facets=ports[0]))
    gf=g[:,vf]
    system=bmat([[a[vf][:,vf],-gf.T],[gf,None]],format='csc')
    sol=spsolve(system,np.r_[forcing[vf],np.zeros(pres.N)])
    vel=np.zeros(v.N)
    vel[vf]=sol[:len(vf)]
    flow=forcing@vel
    vel/=flow
    return p,k,free,phi,v,a,vel,1/flow


def run(n,refine):
    w=study.make_window(n)
    length=w.radius*5
    edge=max(c.chamber_radius for c in w.cells)+length
    layout=w.layout('wall',True,axi.Options(box=length,pml=0.))
    rects=tuple(replace(r,x1=edge) if r.region!='gap' else r for r in layout.rects)
    cut=replace(layout,rects=rects,box=(0.,edge,-length,w.depth+length),pml_sides=())
    mesh=build_mesh(cut,Sizing(.00065,max(.008,length/4)).refined(refine)).mesh
    r,z=mesh.p[:,mesh.t].mean(axis=1)
    keep=(z<0)|(z>w.depth)
    for cell in w.cells:
        keep|=(r>cell.inner)&(r<cell.outer)
    bare=mesh.remove_elements(np.flatnonzero(~keep))
    cavity=mesh.remove_elements(np.flatnonzero(keep))
    pr,kr,free,fr,vr,ar,ur,rr=solve(bare,edge,length,w.depth)
    pt,kt,_,ft,vt,at,ut,rt=solve(mesh,edge,length,w.depth)
    ix=index(pr.doflocs,pt.doflocs)
    delta=ft[ix]-fr
    # Assemble the inside and outside terms separately on exactly the shared nodes.
    pc=Basis(cavity,ElementTriP2(),intorder=5)
    kc=asm(axi._kinetic,pc).tocsr()
    ic=index(pc.doflocs,pt.doflocs)
    old=delta@(kr@delta)
    added=ft[ic]@(kc@ft[ic])
    Kr=fr@(kr@fr)
    Kt=ft@(kt@ft)
    extend=np.zeros(vt.N)
    for jr,jt in zip(vr.split_indices(),vt.split_indices()):
        extend[jt[index(vr.doflocs[:,jr],vt.doflocs[:,jt])]]=ur[jr]
    du=extend-ut
    diff=du@(at@du)
    assert abs((Kt-Kr)/(old+added)-1)<2e-7 and abs((rr-rt)/diff-1)<2e-6
    # A single zero-net-flux trial load on the first cavity mouth.
    cell=w.cells[0]
    def mouth(x):
        return np.isclose(x[0],cell.outer)&(np.abs(x[1]-w.depth/2)<cell.neck_width/2)
    @LinearForm
    def trial(v,h):
        return 2*np.pi*h.x[0]*(h.x[1]-w.depth/2)*v
    def load(m):
        faces=m.facets_satisfying(mouth,boundaries_only=True)
        return asm(trial,FacetBasis(m,ElementTriP2(),facets=faces))
    gr,gc=load(bare),load(cavity)
    a=np.zeros(len(gr))
    a[free]=spsolve(kr[free][:,free],gr[free])
    # Fix one additive constant for each disconnected cavity.
    anchors=[np.argmin(np.linalg.norm(pc.doflocs-np.array([[c.outer],[w.depth/2]]),axis=0)) for c in w.cells]
    cf=np.setdiff1d(np.arange(len(gc)),anchors)
    h=np.zeros(len(gc))
    h[cf]=spsolve(kc[cf][:,cf],gc[cf])
    bound=(gr@fr)**2/(gr@a+gc@h)
    assert abs(gc.sum())<1e-15 and 0<bound<Kt-Kr
    return dict(n=n,refine=refine,K_bare=Kr,K_treated=Kt,old_domain_energy=old,
                cavity_energy=added,static_gain_db=DB*np.log(Kt/Kr),
                certificate_K=bound,certified_gain_db=DB*np.log1p(bound/Kr),
                resistance_bare=rr,resistance_treated=rt,unit_flux_difference_dissipation=diff,
                viscous_static_gain_db=DB*np.log(rr/rt))


if __name__=='__main__':
    rows=[run(n,v) for n,v in [(1,.62),(1,1.),(2,.72),(3,.72)]]
    (HERE/'domain.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=1))
