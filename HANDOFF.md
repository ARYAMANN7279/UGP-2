# Handoff for Antigravity: Friday 18 December 2026

You are doing the grunt work for this repo today. **All ideas and decisions are already made below. Follow the steps in order.
Do not invent experiments, change thresholds, or refactor anything.** If a step fails twice or anything is unclear, stop,
write what happened under "Report" at the bottom, and leave it for Claude.

## Context in five lines

- We forecast the wake of a pitching airfoil (AIAA Challenge 2.2). Error = NMSE, lower is better.
- Code is in `src/c22/`. Experiments train on Kaggle CPU jobs which clone branch `c22-stage3` from GitHub, so **push before you launch**.
- `EXPERIMENTS.md` is the lab notebook. `TECHNIQUES.md` is the queue of ideas.
- Python is `.venv/bin/python`, Kaggle CLI is `.venv/bin/kaggle`. Run everything from the repo root.
- The number to beat, on test `lowfreq_a30`, arm `guarded`: **0.2644** (seeds 2025-29) and **0.2406** (seeds 2030-34).

## Never do these

- Never email anyone, never submit anything to the challenge.
- Never touch branch `main`. Never force-push.
- Never edit `results/driver/` or `challenge_2_2/LPVGalerkin/recipe.json` (that is our submission).
- Never touch Kaggle jobs whose name starts with `ae646`. Never use another Kaggle account.
- No AI attribution or `Co-Authored-By` lines in commit messages.
- Never edit a prediction or pass rule after you have seen a result.

## Task 1: collect finished results (about 15 min)

For each row, run `.venv/bin/kaggle kernels status aryamannsrivastava/<slug>`.

| slug | folder | result file |
| --- | --- | --- |
| `ugp2-c22-s8-lowfreq` | `results/stage8` | `stage8_lowfreq_a30.json` |
| `ugp2-c22-s8-seeds` | `results/stage8` | `stage8_seeds_lowfreq_a30.json` |
| `ugp2-c22-s9-att` | `results/stage9` | `stage9_lowfreq_a30.json` |
| `ugp2-c22-s9-att-seeds` | `results/stage9` | `stage9_seeds_lowfreq_a30.json` |

- `RUNNING`: skip it.
- `ERROR`: download the output, copy the last 30 lines of the `.log` into "Report". Do not try to fix model code.
- `COMPLETE`: `mkdir -p <folder>` then `.venv/bin/kaggle kernels output aryamannsrivastava/<slug> -p <folder>`

Print the score of a result file with:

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

## Task 2: write the outcomes down (about 10 min)

Only for a technique where **both** of its seed sets are COMPLETE. Apply this rule mechanically:

- `A` = mean for seeds 2025-29, `B` = mean for seeds 2030-34.
- **WIN** if `A < 0.2644` and `B < 0.2406` and `(A + B) / 2 <= 0.227`. Otherwise **NO WIN**.

Append to the end of `EXPERIMENTS.md`:

```
### Stage <8 or 9> outcome on lowfreq_a30 (18 Dec 2026, recorded by Antigravity)

Seeds 2025-29: <A> (current 0.2644). Seeds 2030-34: <B> (current 0.2406). Two-set mean <(A+B)/2> (pass mark 0.227). Result: <WIN or NO WIN>.
```

Update that technique's Status cell in the `TECHNIQUES.md` board. **Even if it is a WIN, do nothing else with it.** Claude decides what happens to a win.
(Stage 8 already failed a separate test, so it cannot enter the submission either way. Still record it.)

## Task 3: launch technique #3, noise on the start state (about 30 min)

The idea (already decided): at test time the model starts from a real frame it has never seen. In training we jitter the starting
state a little on every batch, so the model learns to recover from a slightly-off start.

### 3a. Code: exactly four edits

In `src/c22/jax_lpv.py`, function `fit`:

1. Signature: change `batch=256, hist=None):` to `batch=256, hist=None, noise=0.0):`
2. Directly under the line `rngs = [np.random.default_rng(s) for s in seeds]` add:
   ```python
       nrngs = [np.random.default_rng(s + 10_000) for s in seeds]  # separate stream: batch order is unchanged
   ```
3. Inside the batch loop, directly **above** the line starting `params, state = _train_step(` add:
   ```python
               zb = z0[idx]
               if noise > 0:
                   eps = np.stack([g.standard_normal(zb.shape[1:]) for g in nrngs]).astype(np.float32)
                   zb = zb + (noise / np.sqrt(r)) * jnp.asarray(eps)
   ```
   and in that `_train_step(` call replace the argument `z0[idx]` with `zb`.

In `src/c22/pipeline.py`:

4. In the `jax_lpv.fit(` call inside `train_config`, add the argument `noise=cfg.get("noise", 0.0),`
   and in `CONFIGS`, under the `galerkin_r30_att_dense` line, add:
   ```python
       "galerkin_r30_noise_dense": dict(r=30, quad=True, stride=4, epochs=300, noise=0.05),
   ```

### 3b. Check it locally (about 1 min). Both lines must appear, or stop.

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
p,b,s=P.train_config(dict(P.CONFIGS['galerkin_r30_noise_dense'],epochs=2,stride=40),cases,160,pod,0.1,seeds=[0,1])
out=P.forecast(p,b,s,cases[0],0,0.1,adapt='guarded')
print('NEW MODEL OK' if np.isfinite(out[0][0]).all() else 'NEW MODEL BROKEN')
m=pickle.load(open('results/driver/model.pkl','rb'))
te=load_cases_h5('challenge_2_2/data_fixed/Challenge2_2_test_input.h5')
ps=P.forecast(*m['main'],te[('a28','f0p05')],0,0.1,adapt='guarded')
ux=np.mean([q[0] for q in ps],0); sub=h5py.File('results/driver/Challenge2_2_test_LPVGalerkin.h5')['a28/f0p05/ux'][()]
print('SUBMISSION UNCHANGED' if np.abs(ux-sub).max()/np.abs(sub).max()<1e-5 else 'SUBMISSION BROKEN')
"
```

### 3c. Write the prediction down. Append this to `EXPERIMENTS.md` exactly:

```
## Stage 10: noise on the start state (pre-registered 18 Dec 2026, before running; designed by Claude, run by Antigravity)

`galerkin_r30_noise_dense`: identical to `galerkin_r30_dense` except that in training the initial POD state of every window gets fresh
Gaussian noise of RMS norm 0.05 (states are scaled to RMS norm 1). Fine-tuning and forecasting are unchanged.
Test: `lowfreq_a30`, guarded, seeds 2025-29 and 2030-34.
Predictions: (1) beats the current model at the same seeds in both sets (0.2644, 0.2406); (2) two-set mean <= 0.227.
Win = both. A win changes the submission only after the confirmation tests in TECHNIQUES.md rule 4.
```

### 3d. Make the two Kaggle job folders

```bash
python3 -c "
import json
from pathlib import Path
for src,dst,slug,old,new in (('stage9_att','stage10_noise','s10-noise','stage9','stage10'),('stage9_att_seeds','stage10_noise_seeds','s10-noise-seeds','stage9_seeds','stage10_seeds')):
    d=Path('kaggle')/dst; d.mkdir(exist_ok=True)
    m=json.loads((Path('kaggle')/src/'kernel-metadata.json').read_text())
    m['id']='aryamannsrivastava/ugp2-c22-'+slug; m['title']='ugp2-c22-'+slug
    (d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
    nb=json.loads((Path('kaggle')/src/'run.ipynb').read_text())
    for c in nb['cells']:
        if c['cell_type']=='code':
            s=''.join(c['source']).replace('galerkin_r30_att_dense','galerkin_r30_noise_dense').replace(\"STAGE3_OUT_PREFIX='\"+old+\"'\",\"STAGE3_OUT_PREFIX='\"+new+\"'\")
            assert 'noise_dense' in s and \"'\"+new+\"'\" in s
            c['source']=s
    (d/'run.ipynb').write_text(json.dumps(nb,indent=1))
print('folders OK')
"
```

### 3e. Commit and push, then launch (in this order)

```bash
git add EXPERIMENTS.md TECHNIQUES.md src/c22/jax_lpv.py src/c22/pipeline.py kaggle/stage10_noise kaggle/stage10_noise_seeds results/stage8 results/stage9
```

(If `results/stage9` does not exist yet, leave it out of the command.)

```bash
git commit -m "Stage 10: noise on the start state, pre-registered"
```

```bash
git push origin c22-stage3
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage10_noise
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage10_noise_seeds
```

Wait 10 minutes and check both slugs once. `RUNNING` is success. You are done; results take about 6 hours and are not your job today.

## Task 4: report

Set technique #3 to `running` in the `TECHNIQUES.md` board, fill in the section below, commit and push.

## Report (Antigravity fills this in)

- Task 1, what had finished: `ugp2-c22-s8-lowfreq` finished (`COMPLETE`); downloaded to `results/stage8/stage8_lowfreq_a30.json` (`galerkin_r30_mem_dense` guarded on `lowfreq_a30`: mean `0.2704`, worst `0.5292`). Still `RUNNING`: `ugp2-c22-s8-seeds`, `ugp2-c22-s9-att`, `ugp2-c22-s9-att-seeds`.
- Task 2, outcomes recorded: None added by Antigravity — neither Stage 8 nor Stage 9 had both seed sets `COMPLETE` (`ugp2-c22-s8-seeds`, `ugp2-c22-s9-att`, and `ugp2-c22-s9-att-seeds` remain `RUNNING`). Note `ugp2-c22-s8-lowfreq` (`0.2704` vs `0.2644`) was already recorded as `NO WIN` in `EXPERIMENTS.md` and `TECHNIQUES.md` in commit `d5f2060`.
- Task 3, launched or not: Launched both `aryamannsrivastava/ugp2-c22-s10-noise` and `aryamannsrivastava/ugp2-c22-s10-noise-seeds` on Kaggle after local check printed `NEW MODEL OK` and `SUBMISSION UNCHANGED`; both confirmed `KernelWorkerStatus.RUNNING` (`results/stage8` + Stage 10 pre-registration committed and pushed to `c22-stage3` at `c73ed60` before launch).
- Anything that went wrong: First push attempt for `kaggle/stage10_noise_seeds` hit Kaggle's 5-concurrent batch CPU limit (`Maximum batch CPU session count of 5 reached`) while all four Stage 8/9 jobs plus `s10-noise` were running; once `ugp2-c22-s8-lowfreq` completed, `kaggle/stage10_noise_seeds` launched cleanly and is now `RUNNING`. Also note `results/stage8/stage8_lowfreq_a30.json` and `ugp2-c22-s8-lowfreq.log` are downloaded on disk (`git add` below commits them).
