"""Verify the physical power observable in an absorbing thermoviscous half-space."""
from arrays import np, study, write

def evaluate(f, trace):
    air=study.AIR
    s=2j*np.pi*f
    p0=air.p_atm
    a=air.rho0*287.05/(air.gamma-1)*air.T_kelvin
    B=air.mu*(287.05*air.gamma/(air.gamma-1))/air.Pr*air.T_kelvin
    # Prescribe positive bulk viscosity for this example.
    eta=4*air.mu/3+.6*air.mu
    X=eta+p0/s
    b=air.rho0*s*B+X*a*s+p0*p0
    d=air.rho0*a*s*s
    disc=np.sqrt(b*b-4*X*B*d)
    k=np.sqrt([2*d/(b+disc),(b+disc)/(2*X*B)])
    k=np.where(k.real<0,-k,k)
    assert k.real.min()>0
    # The acoustic and thermal modes use different unit amplitudes.
    v=np.array([1.,p0*k[1]/(air.rho0*s-X*k[1]**2)])
    th=np.array([p0*k[0]/(a*s-B*k[0]**2),1.])
    coef=np.linalg.solve(np.stack([v,th]),trace)
    velocity=v*coef
    theta=th*coef
    pressure=p0*(k*velocity/s+theta)
    surface=.5*np.real((pressure.sum()+eta*(k@velocity))*velocity.sum().conjugate()
                       +B*(k@theta)*theta.sum().conjugate())
    gram=1/(k.conj()[:,None]+k[None,:])
    diss=.5*(eta*np.vdot(k*velocity,gram@(k*velocity))+
             B*np.vdot(k*theta,gram@(k*theta))).real
    return dict(boundary_power=surface,dissipated_power=diss,
                acoustic_decay_length_m=1/k[0].real,thermal_decay_length_m=1/k[1].real,
                relative_difference=abs(diss/surface-1))

if __name__=='__main__':
    results=[]
    for f in (600,775,950):
        for t in ([1.,0.],[1.,.02j],[0.,.02]):
            row=evaluate(f,t)
            assert row['relative_difference']<5e-8
            results.append(dict(f_hz=f,velocity_m_s=t[0],relative_temperature=t[1],**row))
    write('exterior',results)
    print(max(r['relative_difference'] for r in results))
