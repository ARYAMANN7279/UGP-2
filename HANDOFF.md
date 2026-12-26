# Handoff for Antigravity: Friday 25 December 2026

Claude has already made every idea and decision. **Follow the steps in order, exactly as written.
Do not invent experiments, change numbers or thresholds, or refactor anything.** If a step fails twice or anything is unclear, stop,
write what happened under "Report" at the bottom, and leave it for Claude.

Run everything from the repo root, on branch `c22-stage3`. Python is `.venv/bin/python`, Kaggle CLI is `.venv/bin/kaggle`.
Start with `git pull origin c22-stage3`.

## Never do these

- Never email anyone, never submit anything to the challenge.
- Never touch branch `main`. Never force-push.
- Never edit anything in `results/submission/` or `results/submission/`, or any `recipe*.json` in `challenge_2_2/LPVGalerkin/`: they are our submission.
- Never touch Kaggle jobs whose name starts with `ae646`. Never cancel any running job. Never use another Kaggle account.
- Never install or upgrade anything (ignore the "outdated kaggle version" warning).
- Never edit a file this handoff does not name.
- No AI attribution or `Co-Authored-By` lines in commit messages.
- Never edit a prediction or pass rule after you have seen a result.
- Even if a result is a WIN, do not change the submission. Record it; Claude applies it.

## Background (so the steps make sense; nothing to decide)

Technique #18, "long training windows". The spectral-loss model (our low-frequency model in submission v5) is trained on
55-step windows. At that length its spectral term cannot tell the slow pitching (f = 0.05 and 0.1) apart from the mean,
and that slow band holds most of the remaining error. We train the same model on 100-step windows instead. Stride goes from
4 to 5 so the run stays under Kaggle's 12 h limit. The default stays 55, so every existing model and the submission are unchanged.

## Task 1: launch technique #18 (about 30 min)

### 1a. Code: exactly five edits, all in `src/c22/pipeline.py`

1. Find the line `    att = cfg.get("att", False)` (inside `train_config`). Directly under it add:
   ```python
       hz = cfg.get("horizon", HORIZON)  # Stage 22: training window length
   ```
2. In the line that starts `        for s in range(jax_lpv.HIST_LEN`, change `len(z) - HORIZON, cfg["stride"]` to `len(z) - hz, cfg["stride"]`
3. Change `phi.append(ph[s : s + HORIZON + 1])` to `phi.append(ph[s : s + hz + 1])`
4. Change `tgt.append(z[s + 1 : s + HORIZON + 1])` to `tgt.append(z[s + 1 : s + hz + 1])`
5. In `CONFIGS`, directly under the line that starts `    "galerkin_r30_speccurric_dense":` add these two lines:
   ```python
       # Stage 22: the spectral model trained on 100-step windows instead of 55 (finer frequency bins for the spectral term).
       "galerkin_r30_speclong_dense": dict(r=30, quad=True, stride=5, epochs=300, spec=0.1, horizon=100),
   ```

Leave the line `HORIZON = 55` near the top as it is. Change nothing else.

### 1b. Check it locally (about 2 min). Both `NEW MODEL OK` and `SUBMISSION UNCHANGED` must appear, or stop.

```bash
.venv/bin/python - <<'EOF'
import sys,pickle,numpy as np,h5py
sys.path.insert(0,'src')
from c22.data import load_cases_h5
from c22 import pipeline as P
from c22.baselines import fit_pod_basis
tr=load_cases_h5('challenge_2_2/data/Challenge2_2_train.h5')
cases=[tr[('a25','f0p05')],tr[('a30','f0p4')]]
pod=fit_pod_basis(cases,n_modes=30,max_time_per_case=300)
cfg=dict(P.CONFIGS['galerkin_r30_speclong_dense'],epochs=2,stride=40)
p,b,s=P.train_config(cfg,cases,300,pod,0.1,seeds=[0,1])
out=P.forecast(p,b,s,cases[0],0,0.1,adapt='guarded')
print('NEW MODEL OK' if np.isfinite(out[0][0]).all() else 'NEW MODEL BROKEN')
m=pickle.load(open('results/submission/model.pkl','rb'))
te=load_cases_h5('challenge_2_2/data/Challenge2_2_test_input.h5')
ps=P.forecast(*m['low'],te[('a28','f0p05')],0,0.1,adapt='guarded')
ux=np.mean([q[0] for q in ps],0); sub=h5py.File('results/submission/Challenge2_2_test_LPVGalerkin.h5')['a28/f0p05/ux'][()]
print('SUBMISSION UNCHANGED' if np.abs(ux-sub).max()/np.abs(sub).max()<1e-5 else 'SUBMISSION BROKEN')
EOF
```

### 1c. Create the scoring script `scripts/stage22_score.py` with exactly this content

```python
import json,sys,os
folder,pre=sys.argv[1],sys.argv[2]
def get(name,split):
    p=os.path.join(folder,name+'_'+split+'.json')
    if not os.path.exists(p): return None,None
    r=list(json.load(open(p))[split].values())[0]['guarded']
    fr={}
    for k,v in r['per_case'].items(): fr.setdefault(k.split('@')[0],[]).append(v['mean_nmse'])
    return r['ensemble']['mean_nmse'],' '.join('%s %.3f'%(k,sum(v)/len(v)) for k,v in sorted(fr.items()))
A,fa=get(pre,'lowfreq_a30'); B,fb=get(pre+'_seeds','lowfreq_a30'); C,fc=get(pre+'_a25','lowfreq_a25'); D,fd=get(pre+'_a25_seeds','lowfreq_a25')
for n,x,f in (('A',A,fa),('B',B,fb),('C',C,fc),('D',D,fd)): print(n,'MISSING' if x is None else '%.4f   (%s)'%(x,f))
if A is None or B is None: print('VERDICT: WAIT (main test incomplete)'); sys.exit()
main=A<0.1879 and B<0.2343 and (A+B)/2<=0.190
print('two-set mean %.4f'%((A+B)/2))
if not main: print('VERDICT: NO WIN'); sys.exit()
if C is None or D is None: print('VERDICT: WAIT (main test passed, confirmation incomplete)'); sys.exit()
print('VERDICT:','CONFIRMED WIN' if (C<0.0892 and D<0.0792) else 'MAIN-TEST WIN, NOT CONFIRMED')
```

Test it on the old Stage 18 results: `python3 scripts/stage22_score.py results/stage18 stage18_sc`
It must print `A 0.1912`, `B 0.2127` and `VERDICT: NO WIN`. If not, stop.

### 1d. Write the prediction down. Append this to the end of `EXPERIMENTS.md` exactly

(Only one change allowed: if today is not 25 December 2026, replace `25 Dec 2026` with today's date.)

```
## Stage 22: the spectral model trained on 100-step windows (technique #18; pre-registered 25 Dec 2026, before running; designed by Claude, run by Antigravity)

Why. The spectral loss (#11) is the only idea that has won the main test, and the regime analysis puts 50-65% of v4's held-out
error energy below f = 0.18, at the forced (pitching) time scale. But training uses 55-step windows (5.5 time units), so the spectral
term's frequency bins are 1/5.5 = 0.18 wide: the whole forced band of the low-frequency cases (f = 0.05, 0.1) falls in the first bin
with the mean, and the loss cannot see whether that response is right. A 55-step window also covers only 0.28 (f0p05) and 0.55 (f0p1)
of a pitching cycle, while the forecast is 130 steps. 100-step windows halve the bin width (0.10) and show 0.5-1 cycle of the forcing.

Change. `galerkin_r30_speclong_dense` = `galerkin_r30_spec_dense` (the v4/v5 low-frequency model) with 100-step training windows
instead of 55, and window stride 5 instead of 4 to stay under Kaggle's 12 h. One new config option, `horizon` (default 55, so every
existing config and the submission are unchanged). The horizon curriculum still ramps from 10 steps to the full window over the first
40% of epochs. Fine-tuning on the 70-frame hindcast and the 130-step forecast are unchanged.

Jobs (guarded arm, forecasts saved, CPU, about 8-9 h each, launched together):

| Job | Fold | Seeds | Spectral model on the same fold and seeds |
| --- | --- | --- | --- |
| `ugp2-c22-s22-sl` | `lowfreq_a30` (main test) | 2025-29 | 0.1879 |
| `ugp2-c22-s22-sl-seeds` | `lowfreq_a30` (main test) | 2030-34 | 0.2343 |
| `ugp2-c22-s22-sl-a25` | `lowfreq_a25` (confirmation) | 2025-29 | 0.0892 |
| `ugp2-c22-s22-sl-a25-seeds` | `lowfreq_a25` (confirmation) | 2030-34 | 0.0792 |

Rule (same as Stage 18; applied by scripts/stage22_score.py). A, B = main test at seeds 2025-29, 2030-34; C, D = confirmation.
1. Main test win: A < 0.1879 and B < 0.2343 and (A + B) / 2 <= 0.190.
2. Confirmation, counted only if (1) holds: C < 0.0892 and D < 0.0792. The confirmation jobs run alongside only to save a day;
   they cannot rescue a main-test miss.
3. If (1) and (2) hold: Claude builds a v6 candidate with `config_low` = `galerkin_r30_speclong_dense` (Stage 17 pattern, main
   model reused, checks (a)-(d)), v5 kept. Otherwise record and change nothing.

Predictions. (P1) beats the spectral model on both main-test seed sets: about one in three. (P2) also meets the 10% bar: about one
in six. Central guess: two-set mean about 0.20, any gain coming mostly at f0p05. Risks recorded now: stride 5 means about 25% fewer
optimiser steps; gradients through 100-step rollouts of a shedding flow are noisier; seeds 2030-34 at f0p05 were the spectral
model's unstable spot (0.270).
Rule 6 check before launch: a 2-epoch fit of the new config is finite, and the v5 low-frequency model in results/submission/model.pkl
still reproduces the submitted a28_f0p05 forecast (relative difference below 1e-5).
```

### 1e. Make the four Kaggle job folders

```bash
python3 - <<'EOF'
import json
from pathlib import Path
for src,dst,slug in (('stage18_sc','stage22_sl','s22-sl'),('stage18_sc_seeds','stage22_sl_seeds','s22-sl-seeds'),('stage18_sc_a25','stage22_sl_a25','s22-sl-a25'),('stage18_sc_a25_seeds','stage22_sl_a25_seeds','s22-sl-a25-seeds')):
    d=Path('kaggle')/dst; d.mkdir(exist_ok=True)
    m=json.loads((Path('kaggle')/src/'kernel-metadata.json').read_text())
    m['id']='aryamannsrivastava/ugp2-c22-'+slug; m['title']='ugp2-c22-'+slug
    (d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
    nb=json.loads((Path('kaggle')/src/'run.ipynb').read_text())
    for c in nb['cells']:
        if c['cell_type']=='code':
            s=''.join(c['source'])
            old="STAGE3_OUT_PREFIX='"+src+"'"
            assert s.count('galerkin_r30_speccurric_dense')==1 and s.count(old)==1, src
            s=s.replace('galerkin_r30_speccurric_dense','galerkin_r30_speclong_dense').replace(old,"STAGE3_OUT_PREFIX='"+dst+"'")
            c['source']=s
    (d/'run.ipynb').write_text(json.dumps(nb,indent=1))
print('folders OK')
EOF
```

It must print `folders OK`. Do not edit the `kaggle/stage18_*` folders.

### 1f. Update `TECHNIQUES.md` (three edits)

1. Replace the whole line that starts `| 17 | Mean angle` with:
   ```
   | 17 | Mean angle as a bifurcation parameter (Stage 20) | tell the model the case's mean angle, so it can place 28 deg between the no-shedding 25 deg flow and the shedding 30 deg flow | did not work: every check failed (main test 0.693 vs 0.264, a28 self-check 0.058 vs 0.028) |
   ```
2. Directly under that line, add this new line:
   ```
   | 18 | Long training windows (Stage 22) | train the spectral model on 100-step windows instead of 55, so its spectral term can resolve the slow pitching | running: 4 Kaggle jobs (`ugp2-c22-s22-sl`, `-seeds`, `-a25`, `-a25-seeds`), launched 25 Dec |
   ```
3. At the very end of the file add a blank line and then:
   ```
   - **25 Dec 2026 (Friday handoff; designed by Claude, run by Antigravity):** #18 long training windows (Stage 22) launched, 4 Kaggle jobs, about 8-9 h each. The 25 Dec slot is used: the 25 Dec scheduled run should only check. The other queued techniques (#4, #5, #7, #8, #9, #14, #15) each need new model code, too much for a handoff; #10 overlaps Stage 20, which failed.
   ```

(Same date rule as 1d: if today is not 25 December 2026, use today's date in both places.)

### 1g. Commit and push, then launch (in this order: Kaggle clones the pushed branch)

```bash
git add src/c22/pipeline.py scripts/stage22_score.py EXPERIMENTS.md TECHNIQUES.md kaggle/stage22_sl kaggle/stage22_sl_seeds kaggle/stage22_sl_a25 kaggle/stage22_sl_a25_seeds
```

```bash
git commit -m "Stage 22: spectral model on 100-step training windows, pre-registered"
```

```bash
git push origin c22-stage3
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage22_sl
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage22_sl_seeds
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage22_sl_a25
```

```bash
.venv/bin/kaggle kernels push -p kaggle/stage22_sl_a25_seeds
```

Push the main-test pair first (the order above). Kaggle allows 5 CPU jobs at once. If a push says
`Maximum batch CPU session count of 5 reached`, that is not an error: try that push again every 30 minutes,
and note in the Report when it went through. Write the launch time (IST) of each job in the Report.

## Task 2: collect results and record the outcome

The jobs take about 8-9 hours. Check 9 hours after launch, then once an hour. If you cannot stay that long, go to Task 3
and say so in the Report: Claude collects the results later.

For each slug, run `.venv/bin/kaggle kernels status aryamannsrivastava/<slug>`:
`ugp2-c22-s22-sl`, `ugp2-c22-s22-sl-seeds`, `ugp2-c22-s22-sl-a25`, `ugp2-c22-s22-sl-a25-seeds`.

- `RUNNING`: check again in an hour. If a job is still running 13 hours after its launch, stop waiting and go to Task 3.
- `ERROR`: `mkdir -p results/stage22` then `.venv/bin/kaggle kernels output aryamannsrivastava/<slug> -p results/stage22`,
  and copy the last 30 lines of its `.log` into the Report. Do not fix or relaunch it.
- `COMPLETE`: `mkdir -p results/stage22` then `.venv/bin/kaggle kernels output aryamannsrivastava/<slug> -p results/stage22`

When all four are COMPLETE (or ERROR), run:

```bash
python3 scripts/stage22_score.py results/stage22 stage22_sl
```

If it prints `VERDICT: WAIT`, do not record an outcome; go to Task 3. Otherwise append this to the end of `EXPERIMENTS.md`,
filling each `<...>` from the script's output (numbers exactly as printed; a missing one is written `MISSING`):

```
### Stage 22 outcome (<today's date>, recorded by Antigravity with scripts/stage22_score.py)

Main test (`lowfreq_a30`, guarded): seeds 2025-29 <A> (spectral 0.1879), seeds 2030-34 <B> (spectral 0.2343), two-set mean <two-set mean> (bar 0.190).
Confirmation (`lowfreq_a25`, guarded): seeds 2025-29 <C> (spectral 0.0892), seeds 2030-34 <D> (spectral 0.0792).
Per frequency: A (<A's bracket>); B (<B's bracket>); C (<C's bracket>); D (<D's bracket>).
Verdict: <the text after "VERDICT: ">. Submission unchanged; Claude acts on this.
```

Then replace the status cell of the `| 18 |` row in `TECHNIQUES.md` (the last cell, between the last two `|` characters) with, by verdict:

- `NO WIN` -> `did not work: main test <A> / <B> vs spectral 0.1879 / 0.2343`
- `MAIN-TEST WIN, NOT CONFIRMED` -> `main test won (<A> / <B>), confirmation failed; awaiting Claude`
- `CONFIRMED WIN` -> `confirmed win (<A> / <B>), awaiting Claude; v6 not built`

**Whatever the verdict, do nothing else with it.**

## Task 3: report

Fill in the section below. Then:

```bash
git add HANDOFF.md EXPERIMENTS.md TECHNIQUES.md results/stage22/*.json results/stage22/*.log
```

(If `results/stage22` does not exist yet, leave out the last two paths. Never add the `.preds.npz` files: they are too large.)

```bash
git commit -m "Handoff 25 Dec: Stage 22 launch, results and report"
```

```bash
git push origin c22-stage3
```

## Report (Antigravity fills this in)

- Task 1, launched or not (with launch times):
- Task 2, outcome recorded (verdict line):
- Still running when you stopped:
- Anything that went wrong:
