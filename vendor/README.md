# Vendored PLMFit

This directory contains a selected and adapted subset of [PLMFit](https://github.com/LSSI-ETH/plmfit), developed by LSSI – ETH Zurich. It is the training backend used for the ESM-2 + LoRA experiments in this repository.

## Origin and license

- **Upstream repository:** https://github.com/LSSI-ETH/plmfit
- **Base commit:** [`9264ba7`](https://github.com/LSSI-ETH/plmfit/commit/9264ba768861d50e9ff7b4be9027f6c2d85d5cc6) ("Publication ready", 2025-06-14)
- **License:** MIT, © LSSI – ETH Zurich. The original notice is kept unchanged in [`LICENSE.PLMFit`](LICENSE.PLMFit) and applies to all files under `vendor/plmfit/`, including the modified ones.

The modifications described below are distributed under the same MIT terms. This code is not the upstream package: it is not maintained by the PLMFit authors, and problems found here should not be reported to them unless they also occur in upstream PLMFit.

## Scope of the subset

Only the parts needed for the thesis pipeline were kept:

- ESM-2 as the only protein language model (`language_models/esm/`); ProGen2, ProteinBERT and ESM-C were removed.
- LoRA as the only parameter-efficient fine-tuning method (`models/peft/`, `models/fine_tuners.py`); full retraining and bottleneck adapters were removed.
- Embedding extraction and fine-tuning (`functions/extract_embeddings.py`, `functions/fine_tune.py`); the CLI entry point (`__main__.py`), one-hot, BLOSUM62, categorical training, feature-extraction and prediction functions were removed.
- Helpers in `shared_utils/` were reduced to those used by the remaining code (masked-LM data loading, BLOSUM encoding, FASTA reading, layer-freezing utilities and similar functions were removed).

## Modifications

- **Warm start from a donor checkpoint.** `fine_tune.py` can load LoRA and backbone weights from a previous run (`--model_path`) while discarding the task head. Loading is checked explicitly: no unexpected keys, no missing backbone/LoRA weights, and a matching number of LoRA parameters. This implements condition C5 (adapt on Y, then fine-tune on X).
- **New arguments** in `args_parser.py`: `--keep_checkpoint` to retain a trained checkpoint for downstream jobs, and `--lora_config_path` to select the LoRA configuration file.
- **Pinned model revision.** ESM-2 weights and tokenizer are loaded from `facebook/<esm_version>` at a fixed Hugging Face revision (`08e4846e537177426273712802403f7ba8261b6c`) for reproducibility.
- **Optional DeepSpeed.** DeepSpeed ZeRO-3 is used when CUDA and DeepSpeed are available; otherwise training falls back to a standard strategy, which allows the CPU tests to run.
- **Local logging only.** `logger.py` was rewritten to write logs, JSON metadata and plots to the run directory; remote/server logging was removed.
- **Paths** are taken from the `PLMFIT_PATH` and `DATA_DIR` environment variables.
- **Code formatting.** Source files were normalized during adaptation; upstream comments and docstrings were not retained. Refer to the upstream repository for the original annotated code.

## Relationship to the rest of the repository

The code in `src/thesis_repro/` (pipeline, linear readouts, evaluation, tables and figures) is original to this repository and does not come from PLMFit. The backend is exercised by the tests in `tests/` with a tiny ESM model; see [`docs/VALIDATION.md`](../docs/VALIDATION.md).

If you use this code, please also cite the PLMFit publication.
