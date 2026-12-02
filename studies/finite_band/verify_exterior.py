"""Integrate the exact half-space Stokes pressure for a circular injection patch."""
from scipy.integrate import quad
from verify_field import np, HERE, json, gauss
from scipy.special import j0,j1


def check():
    # Unit total flux, unit patch radius and viscosity. Translate each normal source.
    rad,rw=gauss(36,0,1)
    phi,pw=gauss(90,0,2*np.pi)
    mu,mw=gauss(128,0,1)
    x,y=(rad[:,None]*np.cos(phi)).ravel(),(rad[:,None]*np.sin(phi)).ravel()
    wt=(rad[:,None]*rw[:,None]*pw/np.pi).ravel()
    rows=[]
    for r in (2.,4.,16.,64.):
        z=r*mu
        d2=(r*np.sqrt(1-mu**2)[:,None]-x)**2+y**2+z[:,None]**2
        p=((3*z[:,None]**2-d2)/(np.pi*d2**2.5))@wt
        sign=2*np.pi*r**3*(mw@p)
        ab=2*np.pi*r**3*(mw@abs(p))
        assert abs(sign)<2e-12
        rows.append([r,sign,ab])
    # Independent Fourier-Bessel inversion at one point.
    rxy,z=.6,2.
    d2=(rxy-x)**2+y**2+z*z
    real=((3*z*z-d2)/(np.pi*d2**2.5))@wt
    hankel=quad(lambda k:2/np.pi*k*j1(k)*j0(k*rxy)*np.exp(-k*z),
                0,np.inf,epsabs=1e-13)[0]
    assert abs(hankel-real)<1e-12
    return dict(shells=rows,absolute_shell_limit=8/(3*np.sqrt(3)),
                real_space_pressure=real,spectral_pressure=hankel)


if __name__=='__main__':
    data=check()
    (HERE/'exterior.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
