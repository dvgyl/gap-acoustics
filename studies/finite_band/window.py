"""Integrate the actual axisymmetric thermoviscous window on the frequency axis."""
from arrays import study, C, gauss, write

def main():
    cache={}
    rows=[]
    for n in (4,8,12):
        f,w=gauss(n,600,950)
        vals=[]
        for ff in f:
            p=study.fem_point(1,float(ff),'wall',True)
            cache[str(ff)]=p
            vals.append([p['on_axis_il_db'],p['power_il_db']])
        rows.append(dict(order=n,area=(w*C/f**2)@vals))
        print(rows[-1],flush=True)
        write('window',dict(band_hz=[600,950],quadrature=rows,fields=cache))
if __name__=='__main__':
    main()
