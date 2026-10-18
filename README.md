# Protein transfer learning with ESM-2 and LoRA

Reproduction package for the final results of Federico Nespeca's master's thesis on transfer between protein prediction tasks with ESM-2 650M and LoRA.

The repository contains the final processed datasets and splits, saved-run configurations, selected PLMFit training code, frozen linear readouts, shuffled-label controls, SSE probes, and the numerical reference results. It provides two entry points: reproduce the published tables and figures on CPU, or rerun the experiments from the exact processed inputs on a CUDA GPU.

**Validation:** CPU tests cover numerical aggregation, dataset integrity, an actual one-hot readout, and training/checkpoint/embedding/warm-start paths with a tiny ESM. The complete 650M experiment, all 274 GPU jobs, has been rerun from this public checkout on an RTX 5090. Every fine-tuning metrics file is byte-identical to its thesis run, and donor checkpoints and embeddings contain identical tensors. Recomputed C3/C5 values match the reference within 1.1e-16; the largest remaining difference, 2.9e-6, is in a linear readout refitted on CPU. See [validation details](docs/VALIDATION.md) and [the Linux GPU instructions](docs/GPU.md).

## Reproduce the result tables and figures

Use Python 3.10–3.12 in a virtual environment. From this repository:

```bash
python -m pip install -e ".[test]"
python -m thesis_repro.results --output outputs
python -m pytest
```

The analysis runs on CPU and does not download model weights. Outputs include performance summaries, paired differences, shuffled-label controls, SSE summaries and three PDF figures per task pair. Input hashes and the complete final experiment design are checked before outputs are written.

## Rerun the experiments

Install the GPU environment described in [docs/GPU.md](docs/GPU.md), then run:

```bash
python -m thesis_repro.pipeline prepare --work work
python -m thesis_repro.pipeline plan
python -m thesis_repro.pipeline all --work work
python -m thesis_repro.compare --work work
```

The pipeline runs GPU jobs sequentially, fits the CPU probes, recalculates metrics from predictions, and writes fresh tables and figures under `work/report`. It uses the reference tables only to identify the intended result rows; recomputed values come from the new model outputs and probe fits. The last command reports, by table and condition, how far the recomputed values are from the thesis references.

Individual stages are `prepare`, `plan`, `train`, `probes`, `onehot`, and `collect`. Use `--cell mcsa_ss3` to select a task pair, or `train --job allo_mcsa/cond3_scale_f0_s0_100pct` to select a single job. Dependencies are included automatically. Run `collect` without `--cell` after all six pairs have completed. A completed training job is reused only when its input signature and output hashes still match; incomplete directories require inspection or a new work directory.

The reproduction boundary is the processed dataset, with its original labels and split assignments. Upstream raw-data preprocessing is not rerun. [Data provenance and licenses](docs/DATA.md) explain this boundary and identify the dataset sources.

## Final experimental design

The backbone is ESM-2 650M with LoRA adaptation. The intermediate task is Y and the target task is X.

| Pair (X ← Y) | Target metric | Evaluation |
| --- | --- | --- |
| Allostery ← MCSA | Average precision (AUPRC) | Five folds |
| Allostery ← SS3 | Average precision (AUPRC) | Five folds |
| MCSA ← SS3 | Average precision (AUPRC) | Five folds |
| Meltome ← SS3 | Spearman correlation | FLIP `mixed` split |
| AAV ← Meltome | Spearman correlation | FLIP `one_vs_many` split |
| AAV ← SS3 | Spearman correlation | FLIP `one_vs_many` split |

| Condition | Representation and training |
| --- | --- |
| C1 | One-hot encoding with a linear readout |
| C2 | Frozen pretrained ESM-2 with a linear readout |
| C3 | ESM-2 with LoRA trained directly on X |
| C4 | Frozen ESM-2 adapted to Y, with a new linear readout on X |
| C5 | LoRA adapted to Y, then fine-tuned on X with a new head |

C1, C2 and C4 use L2 logistic regression for classification and Ridge for regression, with regularization selected on validation data. C3 and C5 jointly train LoRA and the task head. The training seed is 42. The `seed` column in `runs.csv` identifies subset draws, not independent training seeds.

C3 and C5 use 20%, 50% and 100% of the target training data. Classification uses five subset draws per fold at 20%, three at 50%, and one at 100%. Regression uses one run per fraction on the published split. C1, C2 and C3 are shared between pairs with the same target. The 342 rows therefore describe the six comparisons and are not 342 independent training runs.

Performance SD describes the rows within a condition and fraction. Paired differences first match the subset draw within each fold and then average within fold. Their SD and Student-t 95% intervals use the five folds. Regression differences are descriptive, with no estimated SD or confidence interval.

## Controls

Shuffled-label controls use one donor-label permutation and one frozen and one warm-start sentinel per pair. Their baseline and transfer references are the matching sentinel runs, not cross-validation means.

SSE uses four linear probes: A, pretrained embeddings; B, pretrained embeddings concatenated with donor logits; C, donor-adapted embeddings; D, donor logits alone. A and C coincide with the official C2 and C4 readouts. There are 18 evaluation units and 72 probe results. These controls are exploratory; SSE does not establish causal mediation.

## Layout

```text
data/reference/       Final run-level metrics, reference summaries and hashes
data/processed/       Sixteen exact input CSVs, compressed with gzip
configs/              Experiment graph, six head configurations and LoRA settings
src/thesis_repro/     Pipeline, linear readouts, evaluation, comparison, tables and figures
vendor/plmfit/        Selected and adapted experimental training backend
tests/                Numerical, integrity and training-backend tests
docs/                 Protocol, data provenance, validation and GPU instructions
outputs/              Figures and tables regenerated from reference values
work/                 New training runs, features, probes and recomputed results
```

`manifest.json` records the hashes of the English reference tables and their original source CSVs. Numerical precision is preserved. The reference summaries independently check the reimplemented aggregation against the final thesis values. The plotting code is adapted from the script used for the thesis figures.

## Protocol and attribution

[docs/PROTOCOL.md](docs/PROTOCOL.md) specifies the effective training settings, validation-based regularization, pooling, target precision and evaluation rules. The executable manifest is derived from the actual saved run metadata, including differences between donor tasks and target tasks.

The training backend is adapted from [PLMFit](https://github.com/LSSI-ETH/plmfit); its MIT notice is retained in `vendor/LICENSE.PLMFit`. The repository software is MIT-licensed. Dataset licenses are listed separately in [docs/DATA.md](docs/DATA.md).
