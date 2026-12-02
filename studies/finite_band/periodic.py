"""Integrate each side of every lattice diffraction threshold separately."""
from arrays import np, gauss, C, P, periodic, write

def main():
    ids=np.arange(-12,13)
    shells=np.unique(ids[:,None]**2+ids**2-ids[:,None]*ids)
    wood=C*2*np.sqrt(shells)/(P*np.sqrt(3))
    edges=np.unique(np.r_[20,20000,np.arange(100.,20000,100),wood[(wood>20)&(wood<20000)]])
    rows=[]
    for order,cutoff in [(10,80),(18,80),(18,140),(24,200),(28,260)]:
        x,w=gauss(order,0,1)
        # This variable change also resolves the square root at a grating edge.
        f=(edges[:-1,None]+np.diff(edges)[:,None]*(1-np.cos(np.pi*x))/2).ravel()
        wt=(np.diff(edges)[:,None]*(w*np.sin(np.pi*x)*np.pi/2)).ravel()
        value=wt@(periodic(f,cutoff)*C/f**2)
        rows.append(dict(order=order,reciprocal_cutoff=cutoff,area=value))
        print(rows[-1],flush=True)
        write('periodic',dict(diffraction_thresholds_hz=wood[(wood>20)&(wood<20000)],rows=rows))
if __name__=='__main__':
    main()
