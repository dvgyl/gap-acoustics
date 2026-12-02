"""Evaluate the reference-only geometric upper bound using bare array spectra."""
from verify_arrays import ClusterField, A, P, HERE, ROOT, DB, AIR, C, np, json


def calculate(ring):
    model=ClusterField(ring)
    n=len(model.xy)
    surface=np.pi*A*A
    length=A*np.einsum('k,kij->ij',model.weights.sum(1),model.counts)+.025*np.eye(len(model.mult))/2
    conductivity=surface/2*(model.mult@np.linalg.solve(length,np.ones(len(length))))
    prefix=2*(surface/(A*conductivity))**2
    # The angular integral avoids subtracting two small Rayleigh terms at low frequency.
    fl=np.geomspace(.02,20.,280)
    ang=model.call(fl)[0,:,1:]
    low_u=np.log(np.linalg.norm(ang,axis=1)*2*np.pi*fl/C*surface/conductivity)
    f=np.unique(np.r_[np.geomspace(20,20000,5501),np.arange(500.,2500.,1.),np.arange(20000.,160001.,20.)])
    u=[]
    for ff in np.array_split(f,200):
        q,z=model.flows(ff)
        p=np.einsum('fi,fij,fj,i->f',q[0].conj(),z.real,q[0],model.mult).real
        u.extend(.5*np.log(prefix*p))
    f=np.r_[fl[:-1],f]
    u=np.r_[low_u[:-1],u]
    perimeter=2*np.pi*A+6*ring*P
    geom=DB*np.pi**2*(perimeter/8-.025-conductivity/np.pi)
    vals=[]
    for end in (40000,80000,160000):
        sel=f<=end
        # u approaches this value when the disc impedance tends to its plane-wave limit.
        hi=.5*np.log(prefix*n/4)
        integral=DB*(np.trapezoid(u[sel][::-1],C/f[sel][::-1])+C/end*hi)
        vals.append([end,integral,integral+geom])
    return dict(n=n,K_m=conductivity,perimeter_m=perimeter,geometry_term_db_m=geom,
                cutoff_reference_and_bound=vals)


if __name__=='__main__':
    rows=[calculate(i) for i in range(4)]
    old=json.loads((ROOT/'results/finite_window_collapse.json').read_text())['data']['discs']
    for row,archive in zip(rows,old):
        row['archived_wideband_power_db_m']=archive['power']['integral_db_m']
        assert row['cutoff_reference_and_bound'][-1][2]>row['archived_wideband_power_db_m']
    (HERE/'power_bound.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
