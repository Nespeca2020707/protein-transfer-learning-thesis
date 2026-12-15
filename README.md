# When does an intermediate task help ESM-2?

Does learning to predict a protein’s secondary structure help a model identify catalytic residues?

This was one of six task pairs I studied in my master’s thesis using ESM-2 (650M) and LoRA. It gave the clearest result. A linear classifier trained on frozen ESM-2 embeddings went from **0.1048 to 0.5214 average precision** when I first adapted ESM-2 to predict secondary structure.

Would that advantage persist if I let the model adapt to the target task as well? Would it grow with fewer labelled examples?

## Two comparisons on the same target

Here the intermediate task is three-state secondary structure prediction (SS3). The target is to identify catalytic residues (MCSA). Each row compares two models on the same five test folds, with and without prior training on SS3.

| What I trained on MCSA | Without SS3 | After SS3 | Gain in average precision |
| --- | ---: | ---: | ---: |
| A linear classifier on frozen embeddings | 0.1048 | 0.5214 | +0.4167 |
| LoRA adapters and a new classifier | 0.0985 | 0.4924 | +0.3939 |

Both rows use the full MCSA training set and a new classifier. What changes between rows is whether the adapters stay frozen or continue to learn. In the second row, they start either from a fresh initialization or from the weights learned on SS3.

To test whether transfer helps more when labels are scarce, I repeated the second comparison on matched subsets of the target training set. On MCSA the gain was **+0.3640 at 20%**, **+0.3792 at 50%** and **+0.3939 at 100%**. The advantage was already large at 20%, but it did not grow as the training set shrank.

## Results across all six pairs

Each entry is the change in the target score after adding the intermediate task, using all target training data. I calculated differences before rounding.

| Intermediate task | Target task | Metric | Frozen embeddings | Fine-tuning |
| --- | --- | --- | ---: | ---: |
| MCSA | Allostery | Average precision | −0.0026 | −0.0018 |
| SS3 | Allostery | Average precision | +0.0243 | +0.0423 |
| SS3 | MCSA | Average precision | **+0.4167** | **+0.3939** |
| SS3 | Meltome | Spearman ρ | +0.1356 | +0.0339 |
| Meltome | AAV | Spearman ρ | −0.0458 | +0.0018 |
| SS3 | AAV | Spearman ρ | −0.0762 | −0.0049 |

For Allostery and MCSA, I averaged paired differences over five folds. The thesis calls average precision AUPRC. Each regression result comes from a single FLIP split. The [full results](data/reference/expected_deltas.csv) include fold variability for classification and all three training fractions for fine-tuning.

### What did the controls show?

**Could the SS3 predictions alone explain the MCSA result?** Adding SS3 prediction scores to the original embeddings raised average precision by just 0.0059. Using the SS3-adapted embeddings raised it by 0.4167. The [linear probes](data/reference/sse.csv) show how much a linear classifier could recover from each input.

**Did the intermediate labels matter?** For thermal stability (Meltome), the frozen model’s Spearman correlation rose from 0.4429 to 0.5785 after SS3 training. Even with shuffled SS3 labels it reached 0.5046. That makes it hard to credit the entire gain to learning secondary structure. Each [shuffled-label comparison](data/reference/shuffled.csv) uses one permutation and a matched run per strategy.

## Reading the thesis alongside the code

The thesis (§4.4) and the repository use opposite numbers for **C3 and C4**. The CSV files, scripts and generated figures follow the repository column below.

| Condition | Thesis | Repository |
| --- | :---: | :---: |
| Linear predictor on one-hot sequences | C1 | C1 |
| Linear predictor on frozen pretrained embeddings | C2 | C2 |
| Linear predictor on frozen embeddings after the intermediate task | C3 | C4 |
| Direct fine-tuning on the target | C4 | C3 |
| Intermediate task followed by target fine-tuning | C5 | C5 |

In [the analysis code](src/thesis_repro/results.py), `frozen` is C4 − C2 and `warm` is C5 − C3. C1 is a separate reference for what a linear predictor can learn from the sequence alone.

In the [run table](data/reference/runs.csv), `X` is the target (T in the thesis) and `Y` is the intermediate task (I). For example, `mcsa_ss3` means MCSA ← SS3. Pairs with the same target share their baselines. The `seed` field identifies a subset draw within a fold. The training seed was fixed at 42.

## Recreate the tables and figures

From the repository root, use a Python 3.10–3.12 virtual environment and run

```bash
python -m pip install -e ".[test]"
python -m thesis_repro.results --output outputs
python -m pytest
```

This uses the archived scores on CPU. Open `outputs/paired_deltas.csv` to check the gains above or `outputs/figures/` to inspect individual task pairs.

The [GPU guide](docs/GPU.md) covers retraining from the [processed datasets and fixed splits](docs/DATA.md). Raw data preparation is outside the scope of this repository. The [protocol](docs/PROTOCOL.md) describes the training and evaluation settings. The [validation report](docs/VALIDATION.md) records the October 2026 GPU rerun and compares it with the original thesis runs.

## Thesis and credits

Federico Nespeca, *Strategie di transfer learning per l’ottimizzazione di modelli di apprendimento automatico in biologia*. Master’s thesis in Genetics and Molecular Biology, Sapienza University of Rome, 2025–2026. Supervised by Prof. Allegra Via.

The training code builds on [PLMFit](https://github.com/LSSI-ETH/plmfit). See the [MIT license](LICENSE), [PLMFit notice](vendor/LICENSE.PLMFit) and [dataset licenses](docs/DATA.md).
