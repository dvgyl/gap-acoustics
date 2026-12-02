"""Calculate the threshold with FFT convolution and a common Krylov subspace."""
import os
import sys
from time import perf_counter
import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import solve
from scipy.special import roots_legendre
from arrays import HERE, C, A, P, DB, study, DEPTH, HEIGHT, area, write, radiation, pair_amplitude

class FastHex:
    def __init__(self,ring):
        m,n=np.mgrid[-ring:ring+1,-ring:ring+1]
        pick=abs(m+n)<=ring
        m,n=m[pick],n[pick]
        key=np.sort(abs(np.column_stack((m,n,-m-n))),axis=1)
        _,self.rep,self.group,mult=np.unique(key,axis=0,return_index=True,return_inverse=True,return_counts=True)
        self.w=np.sqrt(mult)
        self.n=len(m)
        self.norm=np.sqrt(self.n)
        side=next_fast_len(4*ring+1)
        self.shape=(side,side)
        self.loc=(m+ring)*side+(n+ring)
        offset=np.arange(side)
        offset[offset>2*ring]-=side
        dm,dn=np.meshgrid(offset,offset,indexing='ij')
        d2=dm**2+dm*dn+dn**2
        self.keys,self.index=np.unique(d2,return_inverse=True)
        self.buffer=np.zeros(self.shape,complex)
        self.selector=self.loc[self.rep]

    def spectra(self,kernel,co,si,h,tol):
        """Use the Arnoldi residual of all three shifted solves to stop."""
        n=len(self.w)
        kfft=fft2(kernel[self.index].reshape(self.shape))
        def apply(q):
            self.buffer.flat[self.loc]=(q/self.w)[self.group]
            return self.w*ifft2(kfft*fft2(self.buffer)).ravel()[self.selector]
        # Renormalized real source. Weighted coordinates preserve the power form.
        basis=np.zeros((n,min(n,180)+1),complex,order='F')
        basis[:,0]=self.w/self.norm
        hess=np.zeros((basis.shape[1],basis.shape[1]-1),complex)
        for j in range(basis.shape[1]-1):
            v=apply(basis[:,j])
            old=basis[:,:j+1]
            proj=old.conj().T@v
            v-=old@proj
            extra=old.conj().T@v
            v-=old@extra
            hess[:j+1,j]=proj+extra
            hess[j+1,j]=np.linalg.norm(v)
            d=j+1
            if d==n or d==basis.shape[1]-1 or d in (4,8,12,18,26,38,54,76,102,136):
                k=hess[:d,:d]
                eye=np.eye(d)
                u=co*k+si*eye
                vmat=si*k+co*eye
                rhs=eye[:,0]
                common=solve(u,rhs,check_finite=False)
                qr=solve(2*vmat,common,check_finite=False)
                qt=solve(2*vmat+h*u,common,check_finite=False)
                errors=abs(hess[d,j])*np.array([abs(co*common[-1]),abs(2*si*qr[-1]),abs((2*si+h*co)*qt[-1])])
                err=max(errors[0],max(errors[1:])/np.linalg.norm(common))
                if err<tol or d==n:
                    pr,pt=[(np.vdot(q,k@q)).real for q in (qr,qt)]
                    assert min(pr,pt)>0
                    return [-DB*np.log(abs(qt[0]/qr[0])),-DB/2*np.log(pt/pr),err,d]
            if d!=n and hess[d,j]!=0:
                basis[:,d]=v/hess[d,j]
        # A difficult shift can require the full orbit solve. Assemble its columns
        # by convolution. Use the original matrix as an independent fallback.
        k=np.column_stack([apply(q) for q in np.eye(n)])
        eye=np.eye(n)
        u=co*k+si*eye
        v=si*k+co*eye
        b=self.w/self.norm
        common=solve(u,b,check_finite=False)
        qr,qt=[solve(mat,common,check_finite=False) for mat in (2*v,2*v+h*u)]
        pr,pt=[np.vdot(q,k@q).real for q in (qr,qt)]
        return [-DB*np.log(abs(np.vdot(b,qt)/np.vdot(b,qr))),-DB/2*np.log(pt/pr),0.,n]


def fast_radiation(f,keys,nodes=10):
    # Remove the central travel time and the leading 1/d decay. The remaining
    # amplitude is smooth in the inverse separation. Use Chebyshev interpolation.
    ka=study.AIR.k(f)*A
    cheb_nodes=np.cos(np.pi*(np.arange(nodes)+.5)/nodes)
    inv_max=A/P
    sample=(1+cheb_nodes)*inv_max/2
    amps=[]
    for inv in sample:
        d=1/inv
        amps.append(pair_amplitude(ka,d))
    coef=np.polynomial.chebyshev.chebfit(cheb_nodes,np.array(amps),nodes-1)
    dist=np.sqrt(keys[1:])*P/A
    x=2/(dist*inv_max)-1
    vals=np.polynomial.chebyshev.chebval(x,coef)
    values=np.empty((len(f),len(keys)),complex)
    values[:,0]=study.disc_z(ka)
    values[:,1:]=1j*ka[:,None]/dist*np.exp(-1j*ka[:,None]*dist)*vals
    return values


def grid(level):
    # Interlaced grids share points at each refinement.
    edges=[20,200,600,950,1450,1800,2400,4000,6000,10000,14000,20000]
    count=np.array([12,18,20,25,15,12,16,14,20,20,20])*level
    return np.unique(np.concatenate([np.linspace(a,b,n+1) for a,b,n in zip(edges,edges[1:],count)]))


def run(ring, level, tol=2e-8):
    start=perf_counter()
    geo=FastHex(ring)
    f=grid(level)
    k=study.AIR.k(f)
    kernels=fast_radiation(f,geo.keys)
    sh=study.shunt(f,HEIGHT,study.TUNING,study.Q_HR)
    oldfile=HERE/f'final_spectra_{ring}.npz'
    known={}
    if oldfile.exists() and os.environ.get("HEX_RECOMPUTE") != "1":
        with np.load(oldfile) as old:
            known=dict(zip(old['f'],old['spectra']))
    rows=[]
    for i,ff in enumerate(f):
        if ff in known:
            rows.append(known[ff])
        else:
            rows.append(geo.spectra(kernels[i],np.cos(k[i]*DEPTH/2),1j*np.sin(k[i]*DEPTH/2),sh[i],tol))
    rows=np.array(rows)
    known.update(zip(f, rows))
    all_f=np.array(sorted(known))
    np.savez(oldfile,f=all_f,spectra=np.array([known[ff] for ff in all_f]))
    fine=area(f,rows[:,:2].T)
    coarse=area(f[::2],rows[::2,:2].T) if level%2==0 else None
    out=dict(ring=ring,n=geo.n,diameter_m=2*P*ring+2*A,level=level,samples=len(f),
             area=fine,coarse=coarse,max_krylov_residual=rows[:,2].max(),
             max_krylov_dimension=rows[:,3].max(),seconds=perf_counter()-start)
    print(out,flush=True)
    write(f'ring_{ring}',out)


if __name__=='__main__':
    level=int(sys.argv[1])
    for arg in sys.argv[2:]:
        run(int(arg),level)
