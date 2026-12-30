# Handoff for Antigravity: Friday 1 January 2027

Claude has made every idea and decision. **Follow the steps in order, exactly as written. Do not invent experiments, change numbers or thresholds, or refactor anything.**
If a step fails twice or anything is unclear, stop, write what happened under "Report" at the bottom, and leave it for Claude.

Run everything from the repo root, on branch `c22-stage3`. Python is `.venv/bin/python`, Kaggle CLI is `.venv/bin/kaggle`. Start with `git pull origin c22-stage3`.

## Never do these

- Never email anyone, never submit anything to the challenge.
- Never touch branch `main`. Never force-push.
- Never edit anything in `results/submission/`, any `recipe*.json`, or `src/`: the submission and the code are Claude's.
- Never touch Kaggle jobs whose name starts with `ae646`. Never cancel a running job. Never use another Kaggle account.
- Never install or upgrade anything (ignore the "outdated kaggle version" warning).
- Never edit a file this handoff does not name.
- No AI attribution or `Co-Authored-By` lines in commit messages.
- Even if a result looks like a win, do not change the submission. Record it; Claude applies it.

## Background (nothing to decide)

Stage 25b: submission v7 candidate. The four low-model cases would be forecast by the average of three models (spectral weight 0.1, 0.3, 0.6).
The weight-0.6 model is training on Kaggle (job `ugp2-c22-driver-spec6`). Everything after it is mechanical and listed here.

## Step 1: is the weight-0.6 job finished?

```
.venv/bin/kaggle kernels status aryamannsrivastava/ugp2-c22-driver-spec6
```
If it says RUNNING, stop and write "still running" under Report. If it says ERROR or CANCEL, stop and report it. If COMPLETE, go on.

## Step 2: download it and build the pool file

```
mkdir -p results/spec6_out results/candidates
.venv/bin/kaggle kernels output aryamannsrivastava/ugp2-c22-driver-spec6 -p results/spec6_out
```
The download is slow and may stop; run it again until `results/spec6_out/model.pkl` exists and the command exits cleanly (a file `model.pkl` of about 4 MB).
```
.venv/bin/python scripts/build_pool_model.py results/spec6_out/model.pkl results/candidates/v7_model.pkl
```
It must print `wrote results/candidates/v7_model.pkl` and the three config names. If it raises an assertion, stop and report the message.

## Step 3: launch the v7 build

```
git add results/candidates/v7_model.pkl && git commit -m "Stage 25b: pooled low-model file for the v7 candidate" && git push origin c22-stage3
.venv/bin/kaggle kernels push -p kaggle/driver_v7
```
Check after 5 minutes that `.venv/bin/kaggle kernels status aryamannsrivastava/ugp2-c22-driver-v7` says RUNNING. Write the time under Report.

## Step 4: when `ugp2-c22-driver-v7` is COMPLETE, run the checks

```
mkdir -p results/v7_out
.venv/bin/kaggle kernels output aryamannsrivastava/ugp2-c22-driver-v7 -p results/v7_out
python3 scripts/check_low_swap.py results/v7_out/Challenge2_2_test_LPVGalerkin.h5 results/submission/Challenge2_2_test_LPVGalerkin.h5 challenge_2_2/data/Challenge2_2_test_input.h5
JAX_PLATFORMS=cpu .venv/bin/python scripts/bifurcation_selfcheck.py --data-dir challenge_2_2/data --test-input challenge_2_2/data/Challenge2_2_test_input.h5 --model results/candidates/v7_model.pkl --part low_pool --out results/v7_out/selfcheck_pool.json
```
The last command takes about 40 minutes. Paste the whole table from `check_low_swap.py`, the `in-sample check` line from `results/v7_out/*.log` (search for "in-sample"), and the last line of the self-check ("a28 mean ...") under Report. Do not interpret them.
Then: `git add results/v7_out/selfcheck_pool.json && git commit -m "Stage 25b: v7 self-check result" && git push origin c22-stage3`.

## Report (Antigravity fills this in)

