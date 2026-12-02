"""Test a two-mode radiation approximation and the low-cutoff size law."""
from arrays import (np, HERE, study, A, C, DB, HEIGHT, DEPTH, P, Geometry, radiation,
                    sample_grid, area, write, ACELL, losses)
from large import fast_radiation
import json

def reduced(f,g,values):
    n=len(g.mult)
    w=np.sqrt(g.mult)
    e=w/np.linalg.norm(w)
    result=[]
    for start in range(0,len(f),64):
        s=slice(start,start+64)
        ff=f[s]
        k=study.AIR.k(ff)
        full=(g.count@values[s].T).T.reshape(-1,n,n)*w[:,None]/w[None,:]
        if n==1:
            red=full
        else:
            vec=full@e
            vec-= (vec@e)[:,None]*e
            vec/=np.linalg.norm(vec,axis=1)[:,None]
            basis=np.stack((np.broadcast_to(e,vec.shape),vec),axis=2)
            red=basis.conj().transpose(0,2,1)@full@basis
        co=np.cos(k*DEPTH/2)[:,None,None]
        si=1j*np.sin(k*DEPTH/2)[:,None,None]
        eye=np.eye(red.shape[-1])
        u,v=co*red+si*eye,si*red+co*eye
        rhs=np.broadcast_to(eye[:,:1],(len(ff),len(eye),1))
        common=np.linalg.solve(u,rhs)
        sh=study.shunt(ff,HEIGHT,study.TUNING,study.Q_HR)[:,None,None]
        qr,qt=[np.linalg.solve(mat,common) for mat in (2*v,2*v+sh*u)]
        pr,pt=[(q.conj().transpose(0,2,1)@red@q).real.ravel() for q in (qr,qt)]
        result.extend(np.column_stack((-DB*np.log(abs(qt[:,0,0]/qr[:,0,0])),-DB/2*np.log(pt/pr))))
    return np.array(result).T

def main():
    reference=json.loads((HERE/'arrays.json').read_text())['geometry']
    f=sample_grid()
    largest=Geometry(6)
    values=radiation(f,largest.keys)
    rows=[]
    for i,old in enumerate(reference):
        g=Geometry(i)
        idx=np.searchsorted(largest.keys,g.keys)
        approx=area(f,reduced(f,g,values[:,idx]))
        # The zero-frequency radiation mass is the static Rayleigh integral.
        low=np.array([.01,.02])
        zm=radiation(low,g.keys)[0].imag/(2*np.pi*low[0]/C)
        mass=(g.count@zm).reshape(len(g.mult),-1)+DEPTH*np.eye(len(g.mult))/2
        ell=g.n/(g.mult@np.linalg.solve(mass,np.ones(len(g.mult))))
        coeff=2*np.pi**2*DB*HEIGHT*ell/C
        row=dict(n=g.n,diameter_m=old['diameter_m'],two_mode=approx,error=approx-old['audio'],
                 effective_length_m=ell,omitted_low_area_per_hz=-coeff)
        if i==0:
            offset=old['audio'][0]-20*coeff
        row['flux_low_cutoff_prediction']=offset+20*coeff
        disk_mass=np.pi*A**2/4*np.sqrt(np.pi/ACELL)*(np.sqrt(g.n)-1)
        row['disk_flux_prediction']=reference[0]['audio'][0]+20*2*np.pi**2*DB*HEIGHT*disk_mass/C
        il_low=losses(low,g,radiation(low,g.keys))
        row['low_coefficient_relative_error']=il_low[:,1]/(-coeff*low[1]**2/C)-1
        assert max(abs(row['low_coefficient_relative_error']))<2e-5
        rows.append(row)
    write('scaling',rows)
    print([(r['n'],r['two_mode'],r['flux_low_cutoff_prediction']) for r in rows],flush=True)

if __name__=='__main__':
    main()
