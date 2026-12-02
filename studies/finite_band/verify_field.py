"""Check local flux and power sum rules with the repository's modal FEM."""
from pathlib import Path
import json
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import root
from scipy.special import jv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from gap_acoustics.fem import axi
from studies import finite_window_collapse as study

AIR = study.AIR
DB = 20 / np.log(10)
C = AIR.c0


def gauss(n, a, b):
    x, w = leggauss(n)
    return a + (b-a)*(1+x)/2, w*(b-a)/2


class WindowField:
    def __init__(self, n, ports, refine, angles=22):
        window = study.make_window(n)
        self.cells = [[axi.HalfCellModes(c, window.depth, loaded, ports, refine)
                       for c in window.cells] for loaded in (False, True)]
        self.bands = np.concatenate([np.column_stack((c.edges[:-1], c.edges[1:]))
                                     for c in self.cells[0]])
        self.ports = ports
        mu, wt = gauss(angles, 0, 1)
        self.sin_angle = np.sqrt(1-mu**2)
        self.angular_weight = np.sqrt(wt)
        # Distances and weights for the same annular Rayleigh integral as axi.
        radii = np.unique(self.bands)
        breaks = np.unique(np.round(np.r_[abs(radii[:, None]-radii).ravel(),
                                         (radii[:, None]+radii).ravel()], 13))
        d, wt = [], []
        for a, b in zip(breaks[:-1], breaks[1:]):
            t, w = gauss(14, 0, 1)
            d.extend(a+(b-a)*(1-np.cos(np.pi*t))/2)
            wt.extend(w*(b-a)*np.sin(np.pi*t)*np.pi/2)
        self.dist = np.array(d)
        self.area = np.pi*np.diff(self.bands**2, axis=1).ravel()
        lens = {(a,b):axi._disc_overlap(self.dist, a, b) for a in radii for b in radii}
        self.kernel = np.stack([(lens[b,d]-lens[a,d]-lens[b,c]+lens[a,c])
                                *wt/(self.area[i]*self.area[j])
                                for i,(a,b) in enumerate(self.bands)
                                for j,(c,d) in enumerate(self.bands)], axis=1)

    def flows(self, f):
        f = np.atleast_1d(f)
        n = len(self.bands)
        k = 2*np.pi*f/C
        z = ((2j*np.pi*AIR.rho0*f[:,None]) *
             (np.exp(-1j*k[:,None]*self.dist) @ self.kernel)).reshape(-1,n,n)
        all_q = []
        for cells in self.cells:
            parity = []
            for odd in (False,True):
                m = z.copy()
                for j, cell in enumerate(cells):
                    ids = slice(j*self.ports,(j+1)*self.ports)
                    m[:,ids,ids] += cell.impedance(f,odd,AIR)
                parity.append(np.linalg.solve(m,np.ones((*m.shape[:2],1)))[:,:,0])
            all_q.append((parity[1]-parity[0])/2)
        return np.array(all_q), z

    def call(self, f):
        f = np.atleast_1d(f)
        chunks = []
        for start in range(0,len(f),96):
            ff = f[start:start+96]
            q, _ = self.flows(ff)
            t = 2*np.pi*ff[:,None,None]*self.sin_angle[None,:,None]/C
            a,b = self.bands.T
            shape = 2*np.pi*(b*jv(1,t*b)-a*jv(1,t*a))/(self.area*t)
            field = np.einsum('faj,cfj->cfa',shape,q)*self.angular_weight
            chunks.append(np.concatenate((q.sum(axis=2)[:,:,None],field),axis=2))
        return np.concatenate(chunks,axis=1)


def norms(h):
    return np.stack((np.abs(h[:,:,0]), np.linalg.norm(h[:,:,1:],axis=2)),axis=-1)


def locate_zeros(model, lo, hi):
    corners = [lo-2j,lo-1200j,hi-1200j,hi-2j,lo-2j]
    grid = np.r_[*[np.linspace(a,b,count,endpoint=False) for a,b,count in
                   zip(corners,corners[1:],[180,450,180,5000])],corners[0]]
    q = np.concatenate([model.flows(chunk)[0][1].sum(1) for chunk in np.array_split(grid,100)])
    step = np.log(q[1:]/q[:-1])
    assert abs(step.imag).max() < np.pi/2 and abs(step.sum()/(2j*np.pi)-1) < 1e-7
    first_moment = ((grid[:-1]+grid[1:])*step/2).sum()/(2j*np.pi)
    def equations(x):
        y = model.flows([complex(*x)])[0][1,0].sum()*1e5
        return [y.real,y.imag]
    solution = root(equations,[first_moment.real,first_moment.imag],tol=1e-10)
    assert solution.success and np.linalg.norm(equations(solution.x)) < 1e-8
    return [complex(*solution.x)]


def check_band(model, band, roots, order, interior=True):
    lo,hi = band
    center = -.5j*(1/lo+1/hi)
    radius = .5*(1/lo-1/hi)
    factor = C*DB*radius
    def field(w):
        return model.call(-1j/(center+radius*w))
    # Uniform panels keep the real-axis quadrature independent of the arc.
    i, wt = gauss(12,-1,1)
    edges = np.linspace(-1,1,65)
    y = ((edges[:-1,None]+edges[1:,None])/2 + i*(edges[1]-edges[0])/2).ravel()
    w = np.tile(wt*(edges[1]-edges[0])/2,len(edges)-1)
    u = np.log(norms(field(1j*y)))
    measured = -factor*w @ (u[1]-u[0])

    th, tw = gauss(order,-np.pi/2,np.pi/2)
    direction = np.exp(1j*th)
    h = 2e-5
    arc_u = np.log(norms(field(direction)))
    du = (np.log(norms(field((1+h)*direction)))-np.log(norms(field((1-h)*direction))))/(2*h)
    arc = np.einsum('f,cfm->cm',tw*np.cos(th),arc_u-du)
    zpen = sum(2*np.pi*((-1j/r-center)/radius).real for r in roots
               if abs((-1j/r-center)/radius)<1)
    arc_diff = -factor*(arc[1]-arc[0])
    result = dict(band_hz=band,order=order,axis_direct=measured[0],axis_arc=arc_diff[0],
                  zero_penalty=factor*zpen,axis_error=arc_diff[0]-factor*zpen-measured[0],
                  power_direct=measured[1],power_arc=arc_diff[1])
    if interior:
        rr,rw = gauss(order,0,1)
        ww = (rr[:,None]*direction).ravel()
        field0 = field(ww)[:,:,1:]
        deriv = (field(ww+h)[:,:,1:]-field(ww-h)[:,:,1:])/(2*h)
        norm2 = np.sum(abs(field0)**2,axis=2)
        cproj = np.sum(field0.conj()*deriv,axis=2)/norm2
        orth = deriv-cproj[:,:,None]*field0
        density = 2*np.sum(abs(orth)**2,axis=2)/norm2
        area_wt = (rw[:,None]*tw*rr[:,None]**2*np.cos(th)).ravel()
        curv = factor*(density @ area_wt)
        result.update(bare_curvature=curv[0],loaded_curvature=curv[1],
                      power_upper=arc_diff[1]+curv[0],
                      power_error=arc_diff[1]+curv[0]-curv[1]-measured[1])
    return result


def main():
    data = {}
    for n in (1,2,3):
        model = WindowField(n,5,.8)
        f = np.array([300.,750.,1200.,1800.])
        q,z = model.flows(f)
        ang = norms(model.call(f))[:,:,1]**2
        bem = np.einsum('cfj,fjk,cfk->cf',q.conj(),z.real,q).real
        bem /= (AIR.rho0*(2*np.pi*f)**2/(2*np.pi*C))[None,:]
        direct = axi.modal_transfer(study.make_window(n),f,'wall',ports=5,refine=.8)
        public_error = np.max(abs(q[1].sum(1)/q[0].sum(1)-direct))
        roots = locate_zeros(model,10,5000) if n>1 else []
        rows = [check_band(model,band,roots,order) for band,order in
                [((600,950),16),((1050,1320),22),((1050,1320),44),((1620,1850),40),((1620,1850),80)]]
        data[str(n)] = dict(zeros_hz=[[r.real,r.imag] for r in roots],public_solver_error=public_error,
                            angular_bem_relative_error=np.max(abs(ang/bem-1)),bands=rows)
        print(n, roots, rows[-1],flush=True)
        (HERE/'field.json').write_text(json.dumps(data,indent=2)+'\n')
        assert public_error < 1e-7 and np.max(abs(ang/bem-1)) < 1e-8
        assert abs(rows[-1]['axis_error']) < 3e-5 and abs(rows[-1]['power_error']) < 1e-4


if __name__ == '__main__':
    main()
