# Reproduction on a Linux GPU node

The full ESM-2 650M pipeline requires a CUDA GPU. The original final environment used Python 3.10, PyTorch 2.11.0 with CUDA 12.8 and Lightning 2.6.5. A 32 GB GPU and substantial host RAM and local scratch space are appropriate for the original workload. GPU training is sequential; do not launch multiple full runs on the same device. The complete matrix contains 274 jobs and is not a short smoke test.

## Install

```bash
git clone https://github.com/Nespeca2020707/protein-transfer-learning-thesis.git
cd protein-transfer-learning-thesis
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[test]" -r requirements-training.txt
```

Use an isolated environment without DeepSpeed. The final protocol uses the single-GPU Lightning path. The pipeline rejects CPU-only execution of full training jobs and does not silently substitute a different model.

On nodes with slow network filesystems, set Hugging Face and temporary checkpoint caches to local scratch:

```bash
export HF_HOME="${TMPDIR:-/tmp}/thesis-huggingface-${USER}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); x=torch.randn(1024,1024,device='cuda'); print((x@x).norm().item())"
```

The model is downloaded from its pinned Hugging Face revision on first use. No credentials are required for that public model. Keep `--work` on storage with space for twelve donor checkpoints, sixteen embedding files, feature caches and run outputs. Main target checkpoints are discarded after evaluation; donor checkpoints are retained for their dependent jobs.

## Validate before the full matrix

```bash
python -m pytest -q
python -m thesis_repro.pipeline prepare --work work
python -m thesis_repro.pipeline plan --job allo_mcsa/cond3_scale_f0_s0_100pct
python -m thesis_repro.pipeline train --work work --job allo_mcsa/cond3_scale_f0_s0_100pct
```

The last command is one real final-protocol training run, with its original epoch cap and early stopping. It is not a reduced-epoch approximation. Verify `work/runs/allo_mcsa/cond3_scale_f0_s0_100pct/complete.json` and the saved metrics. Successful process exit alone is insufficient.

The optional backend tests use tiny randomly initialized ESM models. On GPU nodes they can exercise CUDA, but they do not replace the real 650M run above. No GPU validation of this release is claimed until these steps are executed on the node.

## Run and collect

```bash
python -m thesis_repro.pipeline all --work work
```

Alternatively, train cells separately and then fit probes:

```bash
python -m thesis_repro.pipeline train --cell mcsa_ss3 --work work
python -m thesis_repro.pipeline probes --cell mcsa_ss3 --work work
```

Shared baselines and donor dependencies are automatically scheduled. After every cell has been trained and evaluated:

```bash
python -m thesis_repro.pipeline collect --work work
```

Fresh run-level values are in `work/recomputed`, with their own checksums. Summary tables and 18 figures are in `work/report`. Compare these with `data/reference` and `outputs`; numerical variation across hardware and BLAS/CUDA libraries must be evaluated before asserting equivalence of a full rerun.

Completed training jobs are hash-checked before reuse. Probe files record their dataset, feature and solver identities. The pipeline refuses changed inputs and incomplete training directories. Use a new `--work` directory when intentionally changing the protocol.
