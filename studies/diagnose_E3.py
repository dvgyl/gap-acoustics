"""Diagnosis E3: are our errors inside the spread between the three laboratories?

validate_E3 compares the model with three laboratories (Griffin 2018, Fig. 3:
slit 2 mm x 50 mm) one by one (agreement A8). Two of them fail the 3.3 dB
criterion, and the laboratories differ by about 9 dB per band. This study
reads the stored model values and the measured values from validate_E3.json and
asks, per laboratory and from 250 to 3150 Hz:

- the mean absolute difference between that laboratory and each of the other two;
- whether our error is smaller than that difference;
- in how many bands the model lies between the lowest and the highest laboratory.

Nothing is recomputed or fitted. Run from the project folder: python studies/diagnose_E3.py
"""
from __future__ import annotations

import json

import numpy as np

try:
    from . import validate_common as V
    from . import validate_E3 as E3
except ImportError:
    import validate_common as V
    import validate_E3 as E3

NAME = "diagnose_E3"
LO, HI = 250.0, 3150.0


def main():
    path = V.RESULTS / "validate_E3.json"
    if not path.exists():
        E3.main()
    stored = json.loads(path.read_text())
    r3 = stored["results"]["fig3"]
    fc = np.array(r3["bands_Hz"])
    model = dict(zip(fc, r3["model_R_dB"]["lossy"]))
    labs = {}
    for name, lab in r3["labs"].items():
        labs[name] = {float(f): float(v) for f, v in zip(lab["bands_Hz"], lab["R_meas_dB"])
                      if LO <= f <= HI and v is not None}
    bands_all = sorted(set().union(*[set(v) for v in labs.values()]))
    per_lab = {}
    for name, vals in labs.items():
        own = [model[f] - vals[f] for f in vals]
        other = {}
        for o, ov in labs.items():
            if o == name:
                continue
            common = [f for f in vals if f in ov]
            other[o] = float(np.mean([abs(vals[f] - ov[f]) for f in common]))
        mean_other = float(np.mean(list(other.values())))
        per_lab[name] = dict(model_mae_dB=float(np.mean(np.abs(own))), model_mean_dB=float(np.mean(own)),
                             mae_to_other_labs_dB=other, mean_mae_to_other_labs_dB=mean_other,
                             model_closer_than_other_labs=bool(np.mean(np.abs(own)) < mean_other))
    inside, rows = 0, []
    for f in bands_all:
        vals = [labs[n][f] for n in labs if f in labs[n]]
        lo, hi = min(vals), max(vals)
        ok = bool(lo <= model[f] <= hi) if len(vals) >= 2 else None
        inside += bool(ok)
        rows.append(dict(f_Hz=f, model_dB=model[f], lab_min_dB=lo, lab_max_dB=hi, n_labs=len(vals), inside=ok))
    lab_mean = [np.mean([labs[n][f] for n in labs if f in labs[n]]) for f in bands_all]
    findings = dict(per_lab={n: dict(model_mae_dB=v["model_mae_dB"], mean_mae_to_other_labs_dB=v["mean_mae_to_other_labs_dB"],
                                     model_closer=v["model_closer_than_other_labs"]) for n, v in per_lab.items()},
                    bands_inside_lab_range=f"{inside} of {len(rows)}",
                    model_mae_to_lab_mean_dB=float(np.mean(np.abs(np.array([model[f] for f in bands_all]) - lab_mean))),
                    mean_lab_range_dB=r3["spread_between_series"]["mean_range_dB"])
    out = dict(study=NAME,
               question="Is the model error for each laboratory inside the disagreement between the laboratories?",
               code_version=V.code_version(__file__), air=stored["air"],
               inputs=dict(validate_E3_json_study_sha256=stored["code_version"]["study_sha256"],
                           data=stored["inputs"]),
               findings=findings, results=dict(per_lab=per_lab, bands=rows))
    V.write_result(NAME, out)
    print(json.dumps(findings, indent=1))
    return out


run = main

if __name__ == "__main__":
    main()
