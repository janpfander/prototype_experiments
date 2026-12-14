# Running the factorial design on a Slurm GPU cluster

The prompts are built locally (`fd.batch export`); the cluster only runs them, offline with vLLM
under Slurm. Prompts and code reach the cluster through a Git repository both sides can read
(`$REPO` below); answers come back the same way or by any other file transfer.

```
local (this repo)                       run repository                         cluster
fd.batch export --repo ──► data/<batch>/<model>/*.jsonl.gz ──► sbatch run.sbatch <model> <GPUs> --batch <batch>
                           run.py, run.sbatch, models.*            │
fd.batch import  ◄──────── results/<batch>/<model>/*.jsonl  ◄──────┘
fd.batch report (form only)
fd.run run (bundles + template check)
```

Only the run package goes to the run repository: the files in this folder and the exported
prompts (study materials and the public GSS-based personas).

## Files (copied to the run repository by `fd.batch export --repo`)

| File | What |
|---|---|
| `run.py` | Runner, vLLM + standard library only. One model per call (`--model` = HF id or alias, `--tp` GPUs, `--batch`, `--limit` for a smoke test, `--runs R` for one run only, so runs can go as parallel jobs). One result file per input file, written when complete, so a restarted job (or a follow-up job with `--dependency=afterany`, for a time limit) skips finished files. Splits reasoning from the answer per model (models.json). Checks every answer with `validate.py` (copied from `src/fd/validate.py` by the export, the same rule as the local pipeline) and asks an invalid one again with the call's listed seeds, up to 3 times, in the same job. Records code commit, revision, vLLM version, sampling settings and the files it took in `run-<job id>.json`, one file per job. |
| `run.sbatch` | Slurm template; extra arguments go to `run.py`. |
| `models.txt` | `<HF id> <revision> <GPUs>` per model, for downloading the weights beforehand. |
| `models.json` | Per model: HF id, revision (last commit before 2026-09-02, the first public presentation of the human results), vLLM engine arguments, environment variables, reasoning switch (`thinking_kwargs`), reasoning tags and whether the chat template opens them (`think_start_in_prompt`). Checked against each repository's chat template at the pinned revision and the vLLM recipes. |
| `status.py` | Progress per model: `python3 status.py <batch> [--out results]`. |

Software and hardware: vLLM 0.35.0 for all models; weights in the cluster's Hugging Face cache,
downloaded beforehand, jobs run offline; MiniMax M3 on a full 8-GPU node, the other large models
on 4 GPUs, the small ones on 1 (see `models.txt`).

## One round

From the pipeline folder (the one with `design.yaml`) with `PYTHONPATH=src` (python = the environment's interpreter); `REPO` = the local
clone of the run repository.

```bash
cd $REPO && git pull && cd -                       # get the latest state of the run repository first
# 1. prompts into the run repository (one batch name per export; never reuse a name)
python -m fd.batch export --out smoke1 --repo $REPO --store smoke1 --runs 1 --personas 2 --max-per-setting 5   # smoke test
python -m fd.batch export --out final1 --repo $REPO                                                            # final (store "results")
# 2. commit + push in $REPO; on the cluster: sbatch run.sbatch <HF id> <GPUs> --batch <name>, one job per model
# 3. back: the results folder of the batch, then
python -m fd.batch import $REPO/results/smoke1 --store smoke1
python -m fd.batch report --store smoke1 --runs 1 --personas 2 --max-per-setting 5      # form only
python -m fd.run run --store smoke1 --runs 1 --personas 2            # bundles + template check
```

Use the same `--store / --runs / --personas / --max-per-setting` for export, report and run.
Answers with an error are not imported, so the next export of the same store holds exactly the
missing calls (new batch name). Each export writes `data/<batch>/manifest.json` with the commit
of this repo (`+uncommitted` if the code differs from it) and the hash of `design.yaml`: commit
this repo before the final export.

## Technical test runs

Test runs may use the target study. They check only the form of the output: calls come back,
JSON parses, values are in range, all settings complete, answers are not cut off, the bundles
pass the template check, and how fast it runs. Predicted effects are not looked at, nothing is
scored or compared with human results, and only technical errors lead to changes. Test answers
stay in their own store (e.g. `--store smoke1`) and are not reused for the final run.
