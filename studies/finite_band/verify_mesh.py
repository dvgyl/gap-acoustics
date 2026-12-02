"""Check the transmission zeros and band areas on two more spatial meshes."""
from verify_field import WindowField, check_band, HERE, DB, C, root, json, np


def check(n, ports, refine, initial):
    model=WindowField(n,ports,refine)
    def residual(x):
        q=model.flows([complex(*x)])[0][1,0].sum()*1e5
        return [q.real,q.imag]
    z=root(residual,initial,tol=1e-10)
    assert z.success and np.linalg.norm(residual(z.x))<1e-8
    f=complex(*z.x)
    band=check_band(model,(1620,1850),[f],40,interior=False)
    freq=np.array([.5,1.,2.])
    q,_=model.flows(freq)
    linear=-np.angle(q[1].sum(1)/q[0].sum(1))/(2*np.pi*freq)
    budget0=DB*np.pi**2*C*linear[0]
    pair=band['zero_penalty']
    return dict(n=n,ports=ports,refine=refine,root_hz=list(z.x),
                band_axis=band['axis_direct'],band_power=band['power_direct'],
                zero_pair_db_m=pair,static_term_db_m=budget0,
                contribution_static_minus_pair=budget0-pair)


if __name__=='__main__':
    rows=[check(n,ports,refine,init) for n,init in [(2,[1709,-8]),(3,[1736,-6])]
          for ports,refine in [(4,.65),(6,1.)]]
    (HERE/'mesh.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
