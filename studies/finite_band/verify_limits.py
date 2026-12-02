"""Check passive network limits, the slit subtraction, and the power identity."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre
from verify_field import AIR, C, DB, HERE, json
from studies import finite_window_collapse as study


def integral(y, omega, sound=1.):
    return 2*np.pi*sound*np.trapezoid(y[::-1],1/omega[::-1])


def slit():
    # Length, speed and density units make w=c=rho=1. Omega is angular frequency.
    omega = np.geomspace(1e-7,1e6,85001)
    s = 1j*omega
    a = 2/np.pi
    scale = 2*np.exp(1.5-np.euler_gamma)
    ext = 2*study.slit_z(omega,0)
    rows = []
    for rt,rr,mt,mr in ((1.7,.85,.9,.6),(1.,1.,.9,.6)):
        # log1p retains precision in the static limit.
        il = DB*np.real(np.log1p((ext+mt*s)/rt)-np.log1p((ext+mr*s)/rr))
        coeff = a*(1/rt-1/rr)
        regular = il-DB*coeff*omega*np.arctan(scale/omega)
        exact = DB*np.pi**2*(mt/rt-mr/rr)
        tail = 2*np.pi/omega[-1]*(DB*np.log(mt*rr/(mr*rt))-DB*coeff*scale)
        vals = []
        for low in (1e-3,1e-5,1e-7):
            ok = omega >= low
            vals.append(dict(cutoff=low,raw=integral(il[ok],omega[ok]),
                             regularized=integral(regular[ok],omega[ok])+tail))
        assert abs(vals[-1]['regularized']-exact)<6e-4
        rows.append(dict(rt=rt,rr=rr,mt=mt,mr=mr,coefficient=coeff,
                         prediction=exact,cutoffs=vals))
    # Matched ideal slit. A finite-depth lumped mass and a damped side resonator.
    zhalf = (ext+.75*s)/2
    y = s*.65/(1+.13*s+.39*s*s)
    il = DB*np.log(abs(1+y*zhalf/2))
    matched = integral(il,omega)+2*np.pi/omega[-1]*il[-1]
    assert abs(matched)<2e-4
    mismatch = DB*np.real(np.log((ext+.9*s)/(ext+.6*s)))
    limits = []
    for i in [0,5000,10000]:
        log = np.log(scale/omega[i])
        limits.append([omega[i],mismatch[i]*log,DB*.3/a])
    return dict(scale=scale,resistive=rows,matched_ideal=matched,
                ideal_unequal_mass_leading_term=limits)


def designs():
    # Normalize each half-opening impedance by its characteristic impedance.
    # All through paths and their upstream/downstream termination are identical.
    f = np.unique(np.r_[np.geomspace(.00001,4e6,35001),np.linspace(500,2000,1201)])
    omega = 2*np.pi*f
    s = 1j*omega
    radius,depth = .015,.025
    zrad = study.disc_z(omega*radius/C)
    tang = np.tan(omega*depth/(2*C))
    zhalf = (zrad+1j*tang)/(1+1j*tang*zrad)
    zp = zhalf/2
    mask = (f>=500)&(f<=2000)
    r = .036
    peak_rows=[]
    for storage in (.01,.1,1.,10.,100.):
        y = s*storage/(1+s*r*storage)
        il = DB*np.log(abs(1+zp*y))
        i = np.argmin(il)
        peak_rows.append(dict(storage_s=storage,minimum_db=il[i],trough_hz=f[i],
                              min_band_db=min(il[mask]),area_db_m=integral(il[mask],omega[mask],C)))
    assert peak_rows[-1]['min_band_db']>10 and abs(peak_rows[-1]['minimum_db'])<.01

    families = []
    for name,branches in [('damped',[(1750,.02,1)]),
                          ('two',[(800,.016,12),(1800,.009,5)]),
                          ('broadband',[(500,.01,2),(850,.012,2),(1400,.01,3),(2300,.009,3)])]:
        # storage is the dimensionless time in omega*cavity depth/c.
        y = sum(s*cap/(1+s/(2*np.pi*tune*q)+(s/(2*np.pi*tune))**2)
                for tune,cap,q in branches)
        il = DB*np.log(abs(1+zp*y))
        curvature = np.sum([cap for _,cap,_ in branches])*(8*radius/(3*np.pi)+depth/2)/(2*C)
        nearby = (f>=.019)&(f<=.021)
        ratio = np.median(-il[nearby]/(DB*omega[nearby]**2*curvature))
        assert abs(ratio-1)<.0001
        families.append(dict(family=name,low_frequency_curvature_ratio=ratio,
                             trough_db=min(il),full_grid_area=integral(il,omega,C)))
    # Same steady resistance and aperture. Replicate identical dead-end side loads.
    resistance = .12
    zstar = resistance/4+zp
    ybase = s*.001/(1+s/(2*np.pi*950*2)+(s/(2*np.pi*950))**2)
    hydraulic=[]
    for count in (1,10,100,1000,10000):
        il=DB*np.log(abs(1+count*zstar*ybase))
        hydraulic.append(dict(branches=count,through_resistance=resistance,
                              min_band_db=min(il[mask]),area_db_m=integral(il[mask],omega[mask],C)))
    # A passive differential compliance across an inertance moves gain above a stop band.
    # The two piston radiation impedances are in series with the passage.
    fr = 600.
    line_mass = 2e-4
    split_mass = 3e-4
    r = 2*zrad+s*(line_mass+split_mass)
    cap = 1/((2*np.pi*fr)**2*split_mass)
    den = 1+s*s*cap*split_mass
    with np.errstate(divide='ignore',invalid='ignore'):
        h = r*den/((2*zrad+s*line_mass)*den+s*split_mass)
        loss = -DB*np.log(abs(h))
    low = (f<fr)&(f>.01)
    band = (f>=500)&(f<=575)
    assert loss[low].min()>-1e-10 and loss[band].min()>4 and loss[f>fr].min()<-3
    return dict(weak_peak=peak_rows,branches=families,hydraulic=hydraulic,
                above_stop=dict(stop_min_db=loss[band].min(),gain_above_db=loss[f>fr].min(),
                                resonance_hz=fr,stop_hz=[500,575]))


def total_power():
    # Two angular modes form an orthonormal basis. Time is in chosen units.
    a,b = .8,1.1
    expected = DB*np.pi**2*(b-np.hypot(a,b))
    w = np.geomspace(1e-7,1e7,72001)
    il = -.5*DB*np.log1p(a*a*w*w/(1+b*b*w*w))
    direct = integral(il,w)
    # F=(1,a*s/(1+b*s)). Integrate its projective curvature over the half-plane.
    th,tw=roots_legendre(110)
    th,tw=th*np.pi/2,tw*np.pi/2
    def moment(r):
        s = r*np.exp(1j*th)
        return np.sum(tw*np.cos(th)*2*a*a/(abs(1+b*s)**2+abs(a*s)**2)**2)
    curvature = quad(moment,0,np.inf,epsabs=1e-12)[0]
    assert abs(direct-expected)<1e-5 and abs(expected+np.pi*DB*curvature)<1e-10
    # An active filter changes the static slope. Its linear power scales as pressure squared.
    ca,cb=3.,1.
    il = .5*DB*(np.log1p((w/cb)**2)-np.log1p((w/ca)**2))
    active = integral(il,w)
    active_exact=DB*np.pi**2*(1/cb-1/ca)
    assert abs(active-active_exact)<3e-5
    return dict(vector_power_integral=direct,analytic_integral=expected,curvature_moment=curvature,
                curvature_budget=-DB*np.pi*curvature,active_integral=active,active_exact=active_exact)


if __name__ == '__main__':
    data = dict(slit=slit(),networks=designs(),global_power=total_power())
    (HERE/'limits.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=1))
