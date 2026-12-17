# Handoff for Antigravity: Friday 18 December 2026, part 2

Part 1 was done perfectly. Same deal for part 2: **all ideas and decisions are already made. Follow the steps in order.
Do not invent experiments, change thresholds, or refactor anything.** If a step fails twice or anything is unclear, stop,
write what happened under "Report" at the bottom, and leave it for Claude.

Run everything from the repo root, on branch `c22-stage3`. Python is `.venv/bin/python`, Kaggle CLI is `.venv/bin/kaggle`.
Start with `git pull origin c22-stage3`.

## Never do these

- Never email anyone, never submit anything to the challenge.
- Never touch branch `main`. Never force-push.
- Never edit `results/driver/` or `challenge_2_2/LPVGalerkin/recipe.json` (that is our submission).
- Never touch Kaggle jobs whose name starts with `ae646`. Never cancel any running job. Never use another Kaggle account.
- No AI attribution or `Co-Authored-By` lines in commit messages.
- Never edit a prediction or pass rule after you have seen a result.

## Task 1: launch technique #12, slower curriculum (about 30 min)

The idea (already decided): training starts by forecasting 10 steps and grows to the full length over the first 40% of epochs.
We stretch that to 80%, so the model masters short forecasts for longer before it is asked for long ones.

### 1a. Code: exactly four edits

In `src/c22/jax_lpv.py`, function `fit`:

1. Signature: change `noise=0.0):` to `noise=0.0, ramp=0.4):`
2. In the line that starts `cur_h = min(`, change `int(0.4 * epochs)` to `int(ramp * epochs)`

In `src/c22/pipeline.py`:

3. Directly under the line `        noise=cfg.get("noise", 0.0),` add:
   ```python
           ramp=cfg.get("ramp", 0.4),
   ```
4. In `CONFIGS`, directly under the `galerkin_r30_noise_dense` line add:
   ```python
       "galerkin_r30_curric_dense": dict(r=30, quad=True, stride=4, epochs=300, ramp=0.8),
   ```

### 1b. Check it locally (about 1 min). Both `NEW MODEL OK` and `SUBMISSION UNCHANGED` must appear, or stop.

```bash
.venv/bin/python -c "
import sys,pickle,numpy as np,h5py
sys.path.insert(0,'src')
from c22.data import load_cases_h5
from c22 import pipeline as P
from c22.baselines import fit_pod_basis
tr=load_cases_h5('challenge_2_2/data/Challenge2_2_train.h5')
cases=[tr[('a25','f0p05')],tr[('a30','f0p4')]]
pod=fit_pod_basis(cases,n_modes=30,max_time_per_case=160)
p,b,s=P.train_config(dict(P.CONFIGS['galerkin_r30_curric_dense'],epochs=2,stride=40),cases,160,pod,0.1,seeds=[0,1])
out=P.forecast(p,b,s,cases[0],0,0.1,adapt='guarded')
print('NEW MODEL OK' if np.isfinite(out[0][0]).all() else 'NEW MODEL BROKEN')
m=pickle.load(open('results/driver/model.pkl','rb'))
te=load_cases_h5('challenge_2_2/data_fixed/Challenge2_2_test_input.h5')
ps=P.forecast(*m['main'],te[('a28','f0p05')],0,0.1,adapt='guarded')
ux=np.mean([q[0] for q in ps],0); sub=h5py.File('results/driver/Challenge2_2_test_LPVGalerkin.h5')['a28/f0p05/ux'][()]
print('SUBMISSION UNCHANGED' if np.abs(ux-sub).max()/np.abs(sub).max()<1e-5 else 'SUBMISSION BROKEN')
"
```

### 1c. Write the prediction down. Append this to `EXPERIMENTS.md` exactly:

```
## Stage 11: slower horizon curriculum (pre-registered 18 Dec 2026, before running; designed by Claude, run by Antigravity)

`galerkin_r30_curric_dense`: identical to `galerkin_r30_dense` except that the training horizon grows from 10 steps to full length
over the first 80% of epochs instead of the first 40%. Fine-tuning and forecasting are unchanged.
Test: `lowfreq_a30`, guarded, seeds 2025-29 and 2030-34.
Predictions: (1) beats the current model at the same seeds in both sets (0.2644, 0.2406); (2) two-set mean <= 0.227.
Win = both. A win changes the submission only after the confirmation tests in TECHNIQUES.md rule 4.
```

### 1d. Make the two Kaggle job folders

```bash
python3 -c "
import json
from pathlib import Path
for src,dst,slug,old,new in (('stage10_noise','stage11_curric','s11-curric','stage10','stage11'),('stage10_noise_seeds','stage11_curric_seeds','s11-curric-seeds','stage10_seeds','stage11_seeds')):
    d=Path('kaggle')/dst; d.mkdir(exist_ok=True)
    m=json.loads((Path('kaggle')/src/'kernel-metadata.json').read_text())
    m['id']='aryamannsrivastava/ugp2-c22-'+slug; m['title']='ugp2-c22-'+slug
    (d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
    nb=json.loads((Path('kaggle')/src/'run.ipynb').read_text())
    for c in nb['cells']:
        if c['cell_type']=='code':
            s=''.join(c['source']).replace('galerkin_r30_noise_dense','galerkin_r30_curric_dense').replace(\"STAGE3_OUT_PREFIX='\"+old+\"'\",\"STAGE3_OUT_PREFIX='\"+new+\"'\")
            assert 'curric_dense' in s and \"'\"+new+\"'\" in s
            c['source']=s
    (d/'run.ipynb').write_text(json.dumps(nb,indent=1))
print('folders OK')
"
```

### 1e. Commit and push, then launch (in this order)

```bash
git add EXPERIMENTS.md src/c22/jax_lpv.py src/c22/pipeline.py kaggle/stage11_curric kaggle/stage11_curric_seeds
```

```bash
git commit -m "Stage 11: slower horizon curriculum, pre-registered"
```

```bash
git push origin c22-stage3
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage11_curric
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage11_curric_seeds
```

Kaggle allows 5 CPU jobs at once. If a push says `Maximum batch CPU session count of 5 reached`, that is not an error:
do Task 2, try that push again every 30 minutes, and note in the report when it went through.
Set technique #12 to `running` in the `TECHNIQUES.md` board once both are launched.

## Task 2: collect results and record outcomes

For each row, run `.venv/bin/kaggle kernels status aryamannsrivastava/<slug>`.

| Technique | slug | folder | result file |
| --- | --- | --- | --- |
| Stage 8, memory (#1) | already downloaded | `results/stage8` | `stage8_lowfreq_a30.json` |
| Stage 8, memory (#1) | `ugp2-c22-s8-seeds` | `results/stage8` | `stage8_seeds_lowfreq_a30.json` |
| Stage 9, attention (#2) | `ugp2-c22-s9-att` | `results/stage9` | `stage9_lowfreq_a30.json` |
| Stage 9, attention (#2) | `ugp2-c22-s9-att-seeds` | `results/stage9` | `stage9_seeds_lowfreq_a30.json` |
| Stage 10, noise (#3) | `ugp2-c22-s10-noise` | `results/stage10` | `stage10_lowfreq_a30.json` |
| Stage 10, noise (#3) | `ugp2-c22-s10-noise-seeds` | `results/stage10` | `stage10_seeds_lowfreq_a30.json` |

- `RUNNING`: skip it. Check again once, two hours later. If it is still running, leave it for Claude on Saturday.
- `ERROR`: download the output, copy the last 30 lines of the `.log` into "Report". Do not try to fix it.
- `COMPLETE`: `mkdir -p <folder>` then `.venv/bin/kaggle kernels output aryamannsrivastava/<slug> -p <folder>`

Print the score of a result file (change the path at the end):

```bash
python3 -c "
import json,sys
d=json.load(open(sys.argv[1]))['lowfreq_a30']
for cfg,arms in d.items():
    r=arms.get('guarded',{})
    if 'ensemble' not in r: print(cfg,'NO RESULT',str(arms)[:500]); continue
    print(cfg,'mean %.4f'%r['ensemble']['mean_nmse'],'worst %.4f'%max(v['mean_nmse'] for v in r['per_case'].values()))
" results/stage8/stage8_lowfreq_a30.json
```

For each stage where **both** result files now exist, apply this rule mechanically:

- `A` = mean for seeds 2025-29, `B` = mean for seeds 2030-34 (the file with `seeds` in its name).
- **WIN** if `A < 0.2644` and `B < 0.2406` and `(A + B) / 2 <= 0.227`. Otherwise **NO WIN**.

Append to the end of `EXPERIMENTS.md`:

```
### Stage <number> outcome, both seed sets (recorded by Antigravity)

Seeds 2025-29: <A> (current 0.2644). Seeds 2030-34: <B> (current 0.2406). Two-set mean <(A+B)/2> (pass mark 0.227). Result: <WIN or NO WIN>.
```

Update that technique's Status cell in the `TECHNIQUES.md` board to `did not work` or `win on main test, awaiting Claude`.
**Even if it is a WIN, do nothing else with it.** Claude runs the confirmation tests.

## Task 3: report

Fill in the section below. Then:

```bash
git add HANDOFF.md EXPERIMENTS.md TECHNIQUES.md results/stage8 results/stage9 results/stage10
```

(Leave out any folder that does not exist yet.)

```bash
git commit -m "Handoff 18 Dec part 2: results and report"
```

```bash
git push origin c22-stage3
```

## Report (Antigravity fills this in)

- Task 1, launched or not:
- Task 2, outcomes recorded:
- Still running when you stopped:
- Anything that went wrong:
