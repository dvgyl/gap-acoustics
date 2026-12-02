"""Collect the final size sweep and plot both observables."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from arrays import HERE, np, write

def read(name):
    return json.loads((HERE/(name+'.json')).read_text())

def main():
    base=read('arrays')
    periodic=read('periodic')['rows'][-1]['area']
    static=base['periodic_archive']['full_axis_from_dc_db_m']
    rows=[]
    for g in base['geometry']:
        rows.append(dict(ring=g['ring'],n=g['n'],D=g['diameter_m'],area=g['audio']))
    for i in [*range(7,32),34]:
        g=read('ring_'+str(i))
        rows.append(dict(ring=i,n=g['n'],D=g['diameter_m'],area=g['area']))
    for g in rows:
        g['audio_percent']=(100*np.array(g['area'])/periodic).tolist()
    crosses=[]
    for label,den in [('periodic_audio',periodic),('periodic_static',static)]:
        for idx,obs in enumerate(['flux','power']):
            i=next(i for i,r in enumerate(rows) if r['area'][idx]>=den/2)
            crosses.append(dict(denominator=label,observable=obs,target=den/2,
                                below=rows[i-1],first_at_or_above=rows[i]))
    assert np.all(np.diff(np.array([r['area'] for r in rows]),axis=0)>0)
    write('summary',dict(areas_db_m={'periodic_audio':periodic,'periodic_static':static},
                         rows=rows,first_crossings=crosses))
    x=np.array([r['D'] for r in rows]); y=np.array([r['audio_percent'] for r in rows])
    fig,ax=plt.subplots(figsize=(7.1,3.55),layout='constrained')
    for i,label,col in [(1,'Total radiated power','#117867'),(0,'Volume flux','#8b4164')]:
        ax.plot(x,y[:,i],lw=1.65,marker='o',ms=2.5,color=col,label=label)
        r=next(g for g in crosses if g['denominator']=='periodic_audio' and g['observable']==('power' if i==1 else 'flux'))
        b=r['first_at_or_above']; ax.scatter(b['D'],b['audio_percent'][i],color=col,s=34,zorder=3)
        ax.annotate(f"{b['D']:.2f} m",(b['D'],b['audio_percent'][i]),
                    xytext=(-13,11 if i else -17),textcoords='offset points',color=col)
    ax.axhline(50,color='.55',ls='--',lw=.9,zorder=0)
    ax.set(xlim=(0,7),ylim=(0,70),xlabel='Aperture diameter (m)',ylabel='Share of periodic audio-band integral (%)')
    ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,loc='upper left')
    fig.savefig(HERE/'crossover.png',dpi=210)
    plt.close(fig)
if __name__=='__main__':
    main()
