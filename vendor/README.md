# Vendored PLMFit

This directory contains a selected and adapted subset of [PLMFit](https://github.com/LSSI-ETH/plmfit), developed by LSSI – ETH Zurich. It is the training backend for the ESM-2 + LoRA experiments in this repository.

## Origin and license

- **Upstream:** https://github.com/LSSI-ETH/plmfit
- **Source:** a modified copy of PLMFit used during the thesis, at commit `dce813dfe5f449da18f6dfd0e483682253b7298b`. This commit belongs to that working copy and does not exist in the upstream repository.
- **License:** MIT, © LSSI – ETH Zurich. The original notice is kept unchanged in [`LICENSE.PLMFit`](LICENSE.PLMFit) and applies to all files under `vendor/plmfit/`, including modified ones. The modifications are distributed under the same terms.

This is not the upstream package and is not maintained by the PLMFit authors. Problems found here should not be reported upstream unless they also occur in PLMFit itself.

## What was kept and changed

What the subset contains, what was excluded, and how it behaves in the final protocol are described in [`docs/PROTOCOL.md`](../docs/PROTOCOL.md#backend-selection). The main additions relative to upstream PLMFit are:

- warm start from a donor checkpoint (`--model_path`): donor backbone and LoRA weights are loaded, the task head is discarded, and missing, unexpected or miscounted LoRA weights raise an error;
- the `--keep_checkpoint` and `--lora_config_path` arguments;
- ESM-2 loaded at a pinned Hugging Face revision.

The code in `src/thesis_repro/` is original to this repository and does not come from PLMFit. If you use this backend, please also cite the PLMFit publication.
