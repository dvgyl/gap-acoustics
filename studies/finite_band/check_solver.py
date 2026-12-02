"""Check the large-array solver against independently assembled orbit matrices."""
from arrays import np, HERE, A, P, C, study, Geometry, radiation, losses, write
from large import FastHex, fast_radiation, DEPTH, HEIGHT

def main():
    f=np.array([20.,120.,600.,800.,950.,1700.,3500.,6900.,11237.,16419.,20000.])
    rows=[]
    for ring in (6,22,30):
        g=Geometry(ring)
        fft=FastHex(ring)
        # Check exact pair transforms at near, intermediate and distant separations.
        ids=np.unique(np.r_[0,1,2,np.linspace(0,len(g.keys)-1,17).astype(int)])
        direct=radiation(f,g.keys[ids])
        kernel=fast_radiation(f,g.keys)
        err=np.max(abs(direct-kernel[:,ids]))
        assert err<1e-9
        # The direct solve uses a different radiation quadrature for every separation.
        
        from verify_field import gauss
        k=study.AIR.k(f)
        ka=k*A
        th,wt=(np.concatenate(v) for v in zip(gauss(38,0,np.pi/2),gauss(38,np.pi/2,np.pi)))
        q,qw=gauss(48,0,1)
        exact=kernel.copy()
        for j,key in enumerate(g.keys[1:],start=1):
            sep=np.sqrt(key)*P/A
            t=-2*np.cos(th)
            d=sep+t
            angle=2*np.arcsin(np.sqrt((4-t*t)/(4*d*sep)))
            v=np.minimum(2,np.sqrt(t[:,None]**2+4*d[:,None]*sep*np.sin(angle[:,None]*q/2)**2))
            lens=2*np.arccos(v/2)-v*np.sqrt(1-(v/2)**2)
            weights=wt*2*np.sin(th)*angle*(lens@qw)/np.pi**2
            exact[:,j]=1j*ka*(np.exp(-1j*ka[:,None]*d)@weights)
        spline=radiation(f,np.array([0]))
        independent=np.column_stack([spline[:,0]]+[study.mutual_disc(ka,np.sqrt(g.keys[j])*P/A,radial_nodes=2048) for j in ids[1:]])
        spline_diff=np.max(abs(independent-kernel[:,ids]))
        direct_il=losses(f,g,exact)
        kern=fast_radiation(f,fft.keys)
        fft_il=np.array([fft.spectra(kern[i],np.cos(ki*DEPTH/2),1j*np.sin(ki*DEPTH/2),hi,1e-9)[:2]
                         for i,(ki,hi) in enumerate(zip(k,study.shunt(f,HEIGHT,study.TUNING,study.Q_HR)))]).T
        mismatch=np.max(abs(fft_il-direct_il),axis=1)
        assert max(mismatch)<1e-5
        rows.append(dict(ring=ring,frequencies=f,kernel_max_abs_error=err,
                         independent_angular_kernel_max_abs_error=np.max(abs(exact-kernel)),
                         spline_kernel_abs_error=spline_diff,direct_vs_fft_max_db=mismatch))
        print(rows[-1],flush=True)
    write('solver_check',rows)
if __name__=='__main__':
    main()
