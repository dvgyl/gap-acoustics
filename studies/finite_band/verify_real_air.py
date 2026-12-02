"""Repeat two thermoviscous window calculations with the independent field solver."""
from verify_field import study, HERE, ROOT, json


if __name__=='__main__':
    old=json.loads((ROOT/'results/finite_window_collapse.json').read_text())['data']['fem']
    if isinstance(old,dict):
        raise TypeError(old.keys())
    rows=[]
    for n,f in [(1,1000.),(2,1200.)]:
        row=study.fem_point(n,f,'wall',True)
        saved=next(p for p in old if p['n']==n and p['f_hz']==f and p['setting']=='wall' and p['lossy'])
        for key in ['on_axis_il_db','power_il_db']:
            assert abs(row[key]-saved[key])<1e-6
        rows.append(row)
    (HERE/'real_air.json').write_text(json.dumps(study.to_jsonable(rows),indent=2)+'\n')
    print([(r['on_axis_il_db'],r['power_il_db']) for r in rows])
