"""Check the fixed-volume sum rule, the finite-band bound and branch damping."""
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from arrays import np, study, DB, C, A, HEIGHT, DEPTH, write
from gap_acoustics import channel

def logpoly(w,cap,res,mass):
    # Stable at small w. Use the two squares near a weakly damped resonance.
    x=cap*mass*w*w
    y=cap*res*w
    if x<.1:
        return .5*np.log1p(x*(x-2)+y*y)
    return .5*np.log((1-x)**2+y*y)

def main():
    volume=study.VOLUME
    cap=volume/study.AIR.p_atm
    r=40000.
    R=r/4
    rb,lb=20000.,10.
    w1,w2=2*np.pi*np.array([600.,950.])
    scale=2*np.pi*C*DB
    full=DB*np.pi**2*C*R*cap
    rows=[]
    for L in (0.,1.,10.,100.,1000.,10000.,100000.):
        def il(w):
            return logpoly(w,cap,rb+R,lb+L)-logpoly(w,cap,rb,lb)
        def integrate_log(a,b):
            return scale*quad(lambda x:il(np.exp(x))*np.exp(-x),np.log(a),np.log(b),
                              epsabs=1e-13,limit=300)[0]
        edges=np.unique(np.r_[1e-10,w1,w2,1e12,1/np.sqrt(cap*lb),1/np.sqrt(cap*(lb+L))])
        numeric=sum(integrate_log(a,b) for a,b in zip(edges[:-1],edges[1:]))
        band=integrate_log(w1,w2)
        def upper(loga):
            a=np.exp(loga)
            def func(x):
                w=np.exp(x)
                z=(R+1j*w*L)/a
                return np.log((abs(1+z)+abs(1-z))/2)/w
            return DB*np.pi**2*C*a*cap+scale*quad(func,np.log(w1),np.log(w2))[0]
        opt=minimize_scalar(upper,bounds=(0,25),method='bounded',options={'xatol':1e-10})
        assert abs(numeric-full)<1e-6 and band<=opt.fun+1e-8
        rows.append(dict(node_inertance=L,full_identity=full,full_quadrature=numeric,
                         band_area=band,host_bound=opt.fun,comparison_resistance=np.exp(opt.x)))
    # Use the thermoviscous bore and the actual piston radiation load on this band.
    air=study.AIR
    zunit=air.Z0/(np.pi*A*A)
    cc=HEIGHT/C
    omega0=2*np.pi*study.TUNING
    def data(f):
        w=2*np.pi*f
        rho,kappa,k=channel.properties(A,f,air,'tube')
        zc=np.sqrt(rho/kappa)/air.Z0
        z=study.disc_z(air.k(f)*A)
        t=1j*np.tan(k*DEPTH/2)
        port=(z+t*zc)/(2*(1+t*z/zc))
        xb=(w/omega0**2-1/w)/cc
        crit=(-abs(port)**2-2*xb*port.imag)/(2*port.real)
        return port,xb,crit
    f=np.linspace(600,950,7001)
    port,xb,crit=data(f)
    i=np.argmax(crit)
    pts=[(float(crit[0]),f[0]),(float(crit[-1]),f[-1])]
    if 0<i<len(f)-1:
        opt=minimize_scalar(lambda x:-data(x)[2],bounds=(f[i-1],f[i+1]),method='bounded')
        pts.append((-opt.fun,opt.x))
    req,freq=max(pts)
    rb_test=req*1.02
    verified_il=DB*np.log(abs(1+port/(rb_test+1j*xb)))
    assert verified_il.min()>0
    write('hydraulic',dict(r=r,allocated_volume_m3=volume,branch_compliance=cap,
                          branch_resistance=rb,branch_inertance=lb,rows=rows,
                          viscous_bore=dict(critical_normalized= req,frequency_hz=freq,
                              critical_pa_s_m3=req*zunit,original_normalized=1/(cc*study.Q_HR*omega0),
                              increased_normalized=rb_test,grid_min_il_db=min(verified_il),
                              grid_max_il_db=max(verified_il),steady_branch_flow=0)))
    print(rows,req,min(verified_il))
if __name__=='__main__':
    main()
