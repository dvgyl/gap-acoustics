"""Integrate the two observables for hexagonal piston arrays."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy import integrate, sparse, special
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_arrays import study, ClusterField, gauss, C, DB, A, P, ACELL

DEPTH, HEIGHT = study.DEPTH, study.HEIGHT


def write(name, obj):
    path = HERE / (name + '.json')
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(study.to_jsonable(obj), indent=2, allow_nan=False) + '\n')
    temp.replace(path)


class Geometry:
    """Use the dihedral symmetry of the hexagon to reduce the linear system."""
    def __init__(self, ring):
        m, n = np.mgrid[-ring:ring+1, -ring:ring+1]
        keep = abs(m+n) <= ring
        m, n = m[keep], n[keep]
        self.xy = np.column_stack((m+n/2, n*np.sqrt(3)/2))
        key = np.sort(abs(np.column_stack((m,n,-m-n))),axis=1)
        _, rep, self.group, self.mult = np.unique(key, axis=0, return_index=True,
                                                  return_inverse=True, return_counts=True)
        self.dist = np.rint(cdist(self.xy[rep],self.xy)**2).astype(int)
        self.keys, inv = np.unique(self.dist,return_inverse=True)
        groups = len(rep)
        rows = (np.arange(groups)[:,None]*groups+self.group).ravel()
        self.count = sparse.coo_matrix((np.ones(rows.size),(rows,inv.ravel())),
                                       shape=(groups**2,len(self.keys))).tocsr()
        self.n = len(m)
        self.ring = ring


def pair_amplitude(ka, sep, panels=70):
    """Remove the centre delay and 1/d decay before evaluating the mutual load."""
    x, w = (np.concatenate(pair) for pair in zip(gauss(panels,0,np.pi/2),gauss(panels,np.pi/2,np.pi)))
    u, uw = gauss(48,0,1)
    t = -2*np.cos(x)
    d = sep+t
    angle = 2*np.arcsin(np.sqrt((4-t*t)/(4*d*sep)))
    v = np.minimum(2,np.sqrt(t[:,None]**2+4*d[:,None]*sep*np.sin(angle[:,None]*u/2)**2))
    lens = 2*np.arccos(v/2)-v*np.sqrt(1-(v/2)**2)
    weights = w*2*np.sin(x)*angle*(lens@uw)*sep/np.pi**2
    return np.exp(-1j*ka[:,None]*t)@weights


def radiation(f, keys):
    ka = study.AIR.k(f)*A
    values = [study.disc_z(ka)]
    for key in keys[1:]:
        sep = np.sqrt(key)*P/A
        values.append(1j*ka*np.exp(-1j*ka*sep)*pair_amplitude(ka,sep)/sep)
    return np.stack(values,axis=1)


def periodic(f, cutoff=100):
    ids = np.arange(-2*cutoff,2*cutoff+1)
    shell = ids[:,None]**2+ids[None,:]**2-ids[:,None]*ids
    shell, mult = np.unique(shell[shell <= cutoff**2], return_counts=True)
    beta = 4*np.pi*np.sqrt(shell)/(np.sqrt(3)*P)
    x = beta[1:]*A
    weight = np.pi*A**2/ACELL*mult*np.r_[1.,(2*special.j1(x)/x)**2]
    parts = []
    for ff in np.array_split(f, max(1,len(f)//48)):
        k = study.AIR.k(ff)
        kz = np.sqrt((k[:,None]**2-beta**2).astype(complex)).conj()
        z = k*((1/kz)@weight)
        co,si = np.cos(k*DEPTH/2),1j*np.sin(k*DEPTH/2)
        h = study.shunt(ff,HEIGHT,study.TUNING,study.Q_HR)
        parts.append(DB*np.log(abs(1+h*(co*z+si)/(2*(co+si*z)))))
    return np.concatenate(parts)


def losses(f, geo, values):
    mult = geo.mult
    n = len(mult)
    iq, ip = [], []
    for lo in range(0,len(f),min(128,max(1,150000//n**2))):
        hi = min(len(f),lo+min(128,max(1,150000//n**2)))
        ff = f[lo:hi]
        z = (geo.count @ values[lo:hi].T).T.reshape(-1,n,n)
        t = study.AIR.k(ff)*DEPTH/2
        co,si = np.cos(t)[:,None,None],1j*np.sin(t)[:,None,None]
        u,v = co*z+si*np.eye(n),si*z+co*np.eye(n)
        h = study.shunt(ff,HEIGHT,study.TUNING,study.Q_HR)[:,None,None]
        # The factors commute. This avoids forming the product of dense matrices.
        common = np.linalg.solve(u,np.ones((len(ff),n,1),complex))
        qr,qt = (np.linalg.solve(arm,common) for arm in [2*v,2*v+h*u])
        def power(q):
            return np.sum(mult[:,None]*q.conj()*(z@q),axis=1).real.ravel()
        pr, pt = power(qr), power(qt)
        assert min(pr.min(),pt.min()) > 0
        iq.extend(-DB*np.log(abs((mult@qt)/(mult@qr))).ravel())
        ip.extend(-DB/2*np.log(pt/pr))
    return np.array([iq,ip])


def area(f, il):
    return integrate.simpson(il*C/f**2, x=f, axis=-1)


def sample_grid(multiplier=1):
    # Every segment includes its two ends for nested frequency checks.
    breaks = [20,600,950,1500,2000,4200,8000,14000,20000]
    nums = np.array([400,400,600,400,800,1200,1600,1600])*multiplier
    return np.unique(np.concatenate([np.linspace(a,b,int(n)+1)
                        for a,b,n in zip(breaks,breaks[1:],nums)]))


def main():
    f = sample_grid()
    geos = [Geometry(r) for r in range(7)]
    values = radiation(f,geos[-1].keys)
    data = []
    archive=json.loads((HERE.parents[3]/'gap-acoustics/results/finite_window_collapse.json').read_text())['data']
    for g in geos:
        il = losses(f,g,values[:,np.searchsorted(geos[-1].keys,g.keys)])
        a = area(f,il)
        mask = (f>=600)&(f<=950)
        if g.ring<4:
            old=archive['discs'][g.ring]
            assert max(abs(a-np.array([old[k]['audio_db_m'] for k in ['on_axis','power']]))) < 5e-5
        data.append(dict(ring=g.ring,n=g.n,orbits=len(g.mult),diameter_m=2*A+2*P*g.ring,
                         audio=a,coarse_audio=area(f[::2],il[:,::2]),
                         subband=area(f[mask],il[:,mask]),
                         band_min_db=il[:,mask].min(axis=1),
                         band_max_db=il[:,mask].max(axis=1),
                         band_min_hz=f[mask][il[:,mask].argmin(axis=1)]))
        print(g.n,a,data[-1]['subband'],flush=True)
    write('arrays',dict(frequency_points=len(f),geometry=data,
                        periodic_archive=archive['periodic'],air=study.AIR.as_dict()))


if __name__=='__main__':
    main()
