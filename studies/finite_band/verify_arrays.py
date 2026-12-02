"""Check power against Rayleigh integrals and the coherent array size limit."""
from scipy.spatial.distance import cdist
from scipy.special import jv, j1
from verify_field import HERE, ROOT, DB, AIR, C, gauss, np, json, check_band
from studies import finite_window_collapse as study

A = study.RADIUS
P = study.PITCH
ACELL = np.sqrt(3)*P**2/2


class ClusterField:
    def __init__(self,rings):
        self.xy = study.cluster(rings)*P
        dist = np.rint(cdist(self.xy/P,self.xy/P)**2).astype(int)
        _,idx,group,mult = np.unique(np.sort(dist,axis=1),axis=0,return_index=True,
                                      return_inverse=True,return_counts=True)
        self.group,self.mult = group,mult
        keys = np.unique(dist)
        self.counts = np.stack([np.stack([(dist[idx][:,group==j]==key).sum(axis=1)
                                          for j in range(len(idx))],axis=1) for key in keys])
        # Pair-distance densities of two unit discs. Transform them directly at complex k.
        nodes=[gauss(60,0,np.pi/2),gauss(60,np.pi/2,np.pi)]
        x,w=(np.concatenate(v) for v in zip(*nodes))
        u,uw=gauss(48,0,1)
        delays,weights=[],[]
        for key in keys:
            sep=np.sqrt(key)*P/A
            if key==0:
                d=1-np.cos(x)
                lens=2*np.arccos(d/2)-d*np.sqrt(1-(d/2)**2)
                weight=w*np.sin(x)*lens/np.pi
            else:
                t=-2*np.cos(x)
                d=sep+t
                angle=2*np.arcsin(np.sqrt((4-t*t)/(4*d*sep)))
                theta=angle[:,None]*u
                v=np.minimum(2,np.sqrt(t[:,None]**2+4*d[:,None]*sep*np.sin(theta/2)**2))
                lens=2*np.arccos(v/2)-v*np.sqrt(1-(v/2)**2)
                weight=w*2*np.sin(x)*angle*(lens@uw)/np.pi**2
            delays.append(d)
            weights.append(weight)
        self.delays,self.weights=np.array(delays),np.array(weights)
        mu,mw=gauss(12,0,1)
        phi,pw=gauss(10,0,np.pi/6)
        directions=np.stack([np.cos(phi),np.sin(phi)],axis=-1)
        self.sin_theta=np.sqrt(1-mu**2)
        self.proj=(self.sin_theta[:,None,None]*(directions@self.xy.T)[None,:,:]).reshape(-1,len(group))
        self.ang_w=np.sqrt((mw[:,None]*pw[None,:]*6/np.pi).ravel())
        self.nphi=len(phi)

    def flows(self,f):
        k=2*np.pi*f/C
        ka=k*A
        vals=1j*ka[:,None]*np.sum(self.weights*np.exp(-1j*ka[:,None,None]*self.delays),axis=2)
        z=np.einsum('fk,kij->fij',vals,self.counts)
        t=k*study.DEPTH/2
        eye=np.eye(len(self.mult))
        u=np.cos(t)[:,None,None]*z+1j*np.sin(t)[:,None,None]*eye
        v=1j*np.sin(t)[:,None,None]*z+np.cos(t)[:,None,None]*eye
        sh=1j*k*study.HEIGHT/(1-(f/study.TUNING)**2+1j*f/(study.Q_HR*study.TUNING))
        mr=2*u@v
        mt=mr+sh[:,None,None]*(u@u)
        ones=np.ones((*mr.shape[:2],1))
        return np.array([np.linalg.solve(m,ones)[:,:,0] for m in (mr,mt)]),z

    def call(self,f):
        chunks=[]
        for fi in np.array_split(f,max(1,(len(f)+47)//48)):
            k=2*np.pi*fi/C
            q,_=self.flows(fi)
            t=k[:,None]*A*self.sin_theta
            piston=np.repeat(2*jv(1,t)/t,self.nphi,axis=1)
            pat=np.exp(1j*k[:,None,None]*self.proj)
            modes=np.einsum('fad,cfd->cfa',pat,q[:,:,self.group])*piston*self.ang_w
            total=q@self.mult
            chunks.append(np.concatenate([total[:,:,None],modes],axis=2))
        return np.concatenate(chunks,axis=1)


def aperture_limit():
    # Unit hexagon circumradius and area. Phi symmetry reduces the angular range.
    mu,mw=gauss(28,0,1)
    phi,pw=gauss(24,0,np.pi/6)
    q=(np.sqrt(1-mu**2)[:,None,None]*np.stack((np.cos(phi),np.sin(phi)),axis=-1)).reshape(-1,2)
    wt=(mw[:,None]*pw*6/np.pi).ravel()
    ang=np.arange(6)*np.pi/3
    vertices=np.stack((np.cos(ang),np.sin(ang)),axis=1)
    area=3*np.sqrt(3)/2
    rows=[]
    for xi in (.5,2.,5.):
        v=xi*q
        shape=np.zeros(len(v),complex)
        for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
            edge=b-a
            normal=np.array([edge[1],-edge[0]])
            shape+=((v@normal)/(1j*np.sum(v*v,axis=1)))*np.exp(1j*v@((a+b)/2))*np.sinc(v@edge/(2*np.pi))
        shape/=area
        limit=xi**2*area/(2*np.pi)*np.sum(wt*abs(shape)**2)
        values=[]
        for rings in (0,1,2,3,8,18,36):
            xy=study.cluster(rings)*P
            length=P*np.sqrt(len(xy)/3)
            patch=np.concatenate([np.exp(1j*(block@xy.T)/length).mean(axis=1)
                                  for block in np.array_split(v,12)])
            t=np.linalg.norm(v,axis=1)*A/length
            patch*=2*j1(t)/t
            finite=xi**2*area/(2*np.pi)*np.sum(wt*abs(patch)**2)
            values.append([len(xy),finite])
        assert abs(values[-1][1]/limit-1)<.001
        rows.append(dict(kL=xi,hexagon_limit=limit,finite=values))
    return rows


def main():
    archive=json.loads((ROOT/'results/finite_window_collapse.json').read_text())['data']
    rows=[]
    for rings,old in enumerate(archive['discs']):
        model=ClusterField(rings)
        f=np.array([300.,750.,1200.,1800.])
        q,z=model.flows(f)
        target=np.einsum('cfi,fij,cfj,i->cf',q.conj(),z.real,q,model.mult).real
        ang=np.sum(abs(model.call(f)[:,:,1:])**2,axis=2)*(2*np.pi*f/C*A)**2/2
        bem_err=float(np.max(abs(ang/target-1)))
        assert bem_err<1e-6
        row=check_band(model,(600,950),[],24)
        assert abs(row['power_error'])<1e-6
        # The full archive uses a finer grid. Sample the same physical audio band independently.
        f=np.unique(np.r_[np.geomspace(20,20000,5001),np.arange(500.,2000.,.5)])
        ilq,ilp=[],[]
        for ff in np.array_split(f,200):
            q,z=model.flows(ff)
            power=np.einsum('cfi,fij,cfj,i->cf',q.conj(),z.real,q,model.mult).real
            ilq.extend(-DB*np.log(abs((q[1]@model.mult)/(q[0]@model.mult))))
            ilp.extend(-DB/2*np.log(power[1]/power[0]))
        recheck=[np.trapezoid(v[::-1],C/f[::-1]) for v in [np.array(ilq),np.array(ilp)]]
        stored=[old[key]['audio_db_m'] for key in ('on_axis','power')]
        assert np.max(abs(np.array(recheck)-stored))<8e-5
        rows.append(dict(n=old['n'],band_check=row,direct_angular_relative_error=bem_err,
                         audio_recheck=recheck,audio_archive=stored,
                         wideband_archive=[old[key]['integral_db_m'] for key in ('on_axis','power')]))
        print(old['n'],recheck,bem_err,flush=True)
    data=dict(coupled=rows,coherent_limit=aperture_limit())
    (HERE/'arrays.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    main()
