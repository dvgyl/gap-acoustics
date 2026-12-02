"""Compare a static pressure overlap with independent full-wave frequency sweeps."""
from verify_field import AIR, C, DB, HERE, WindowField, np, json
from studies import finite_window_collapse as study


def example(n, beta, loaded=True):
    model = WindowField(n,5,.8)
    cells = model.cells[int(loaded)]
    size = len(model.bands)
    # s = 0 gives the real Laplace single-layer mass, from both ports by parity.
    geo = AIR.rho0*model.kernel.sum(axis=0).reshape(size,size)
    volume = 0.
    integrated = []
    for j,cell in enumerate(cells):
        ix = slice(model.ports*j,model.ports*(j+1))
        eig, value = cell.modes[1]
        geo[ix,ix] += (AIR.rho0*(1/eig) @ value).reshape(model.ports,model.ports)
        integrated.append((AIR.rho0**2*(1/eig**2) @ value).reshape(model.ports,model.ports))
        volume += 1/cell.modes[0][1][0,0]
    static_flow = np.linalg.solve(geo,np.ones(size))
    gain = static_flow.sum()/2
    mass_norm = sum(v@m@v for m,v in zip(integrated,static_flow.reshape(-1,model.ports)))
    delta_c = (beta-1)/(AIR.rho0*C**2)
    coefficient = delta_c*(volume-mass_norm)/(2*gain)
    f = np.array([.5,1.,2.,4.,8.])
    _,z = model.flows(f)
    def field(b):
        parity = []
        for odd in (False,True):
            m = z.copy()
            for j,cell in enumerate(cells):
                ix = slice(model.ports*j,model.ports*(j+1))
                m[:,ix,ix] += cell.impedance(f*np.sqrt(b),odd,AIR)/np.sqrt(b)
            parity.append(np.linalg.solve(m,np.ones((*m.shape[:2],1))).sum(axis=1)[:,0])
        return (parity[1]-parity[0])/2
    ratio = field(beta)/field(1.)
    numerical = np.log(abs(ratio))/(2*np.pi*f)**2
    assert np.max(abs(numerical[:3]/coefficient-1))<2e-5
    return dict(n=n,beta=beta,geometry='loaded' if loaded else 'bare',gain=gain,
                static_overlap_m3=(volume-mass_norm)/2,coefficient_s2=coefficient,
                frequency_hz=f.tolist(),measured_s2=numerical.tolist())


if __name__ == '__main__':
    data = [example(n,b) for n,b in [(1,1.8),(2,1.8),(3,1.8),(1,.6)]]
    (HERE/'storage.json').write_text(json.dumps(data,indent=2)+'\n')
    print([(row['n'],row['coefficient_s2']) for row in data])
