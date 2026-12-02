"""Check spatial refinement independently from frequency quadrature."""
from arrays import np, study, DB, C, gauss, write
from gap_acoustics.fem import axi

def main():
    rows=[]
    for refine,length in [(.5,.08),(.75,.08),(1.,.08),(.75,.12)]:
        ff,wt=gauss(6,600,950)
        loss=[]
        for f in ff:
            opt=axi.Options(box=length,pml=length,refine=refine)
            points=[axi.solve(study.make_window(1),float(f),setting='wall',loaded=val,lossy=True,opts=opt)
                    for val in [False,True]]
            (r,qr),(t,qt)=points
            loss.append([-DB*np.log(abs(qt/qr)),-DB/2*np.log(t.W_t/r.W_t)])
        rows.append(dict(refine=refine,box_m=length,pml_m=length,order=6,
                         areas=(wt*C/ff**2)@loss,sample_db=loss))
        write('window_mesh',rows)
        print(rows[-1]['areas'],flush=True)
if __name__=='__main__':
    main()
