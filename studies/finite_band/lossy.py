"""Test the reciprocal-frequency identity with thermoviscous circular bores."""
import numpy as np
from scipy.special import jve
from arrays import ClusterField, study, A, C, DB, DEPTH, HEIGHT, write
from verify_field import check_band, norms
from gap_acoustics import channel

AIR=study.AIR

class ThermoviscousHex(ClusterField):
    def flows(self,f):
        f=np.asarray(f)
        s=2j*np.pi*f
        ka=2*np.pi*f*A/C
        vals=1j*ka[:,None]*np.sum(self.weights*np.exp(-1j*ka[:,None,None]*self.delays),axis=2)
        z=np.einsum('fk,kij->fij',vals,self.counts)
        def diffusion(alpha):
            v=1j*A*np.sqrt(s/alpha)
            return 2*jve(1,v)/(v*jve(0,v))
        rel_rho=1/(1-diffusion(AIR.nu))
        rel_k=1+(AIR.gamma-1)*diffusion(AIR.nu/AIR.Pr)
        prop=s/C*np.sqrt(rel_rho*rel_k)*DEPTH/2
        char=np.sqrt(rel_rho/rel_k)
        co=np.cosh(prop)[:,None,None]
        upper=(char*np.sinh(prop))[:,None,None]
        lower=(np.sinh(prop)/char)[:,None,None]
        eye=np.eye(len(self.mult))
        u,v=co*z+upper*eye,lower*z+co*eye
        sh=s*HEIGHT/C/(1+s/(2*np.pi*study.TUNING*study.Q_HR)+(s/(2*np.pi*study.TUNING))**2)
        common=np.linalg.solve(u,np.ones((*u.shape[:2],1)))
        q=np.array([np.linalg.solve(m,common)[:,:,0] for m in [2*v,2*v+sh[:,None,None]*u]])
        return q,z

def check(ring,orders):
    m=ThermoviscousHex(ring)
    f=np.linspace(600,950,351)
    q,z=m.flows(f)
    power=np.einsum('cfi,fij,cfj,i->cf',q.conj(),z.real,q,m.mult).real
    il=-DB/2*np.log(power[1]/power[0])
    ang=norms(m.call(f))[:,:,1]**2*(2*np.pi*f*A/C)**2/2
    return dict(n=len(m.xy),band_db_range=[min(il),max(il)],
                angular_relative_error=np.max(abs(ang/power-1)),
                certificates=[check_band(m,(600,950),[],n) for n in orders])

def main():
    # Test both diffusion functions against the public real-frequency model.
    f=np.linspace(600,950,51)
    r,ct,_=channel.properties(A,f,AIR,'tube')
    for alpha,ref in [(AIR.nu,1-AIR.rho0/r),(AIR.nu/AIR.Pr,(ct*AIR.rho0*C**2-1)/(AIR.gamma-1))]:
        v=1j*A*np.sqrt(2j*np.pi*f/alpha)
        assert max(abs(2*jve(1,v)/(v*jve(0,v))-ref))<1e-12
    out=[]
    for ring,orders in [(0,[12,24]),(1,[16,28]),(6,[18,32])]:
        out.append(check(ring,orders))
        print(out[-1],flush=True)
        write('lossy',dict(band_hz=[600,950],air=AIR.as_dict(),coupled=out,
                           bore_nu_over_radius2_hz=AIR.nu/(2*np.pi*A**2)))


if __name__=='__main__':
    main()
