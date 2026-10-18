# Validation status

## Verified on the Windows CPU machine

- All 639 files in the supplied private input archive matched their SHA-256 inventory before selection.
- Sixteen packaged datasets preserve the final CSV bytes after decompression. Tests check hashes, columns, row counts and sequence lengths.
- The executable graph contains 240 unique main C3/C5 fits, twelve donor fits, six shuffled warm-start fits and sixteen embedding extractions. Dependency, seed, split, loss and epoch-cap checks use the final run configurations.
- Reference aggregation reproduces 54 performance summaries and 24 paired-difference summaries, including SD and confidence limits, to absolute tolerance 1e-12. All 18 PDF figures are generated.
- Failure-injection tests reject missing or duplicate rows, non-finite metrics, altered hashes, wrong splits, inconsistent sentinels and violations of C2=A or C4=C.
- A real Allostery one-hot fold is refitted from the processed CSV. It selects C=0.001 and reproduces the validation weighted log-loss 0.6887548925915412 within 1e-12. Its AUPRC is 0.04294965563981895 versus archived 0.042948011857362925, an absolute difference of approximately 1.64e-6. The cross-platform test allows 5e-6 for this ranking metric; it does not claim bitwise equality.
- Fifteen unique archived regression prediction files were independently rescored and reproduced the final C3/C5 Spearman values. The evaluation checks the test-row IDs and the actual float16-rounded labels used by PLMFit.
- Tiny ESM integration tests exercise token classification, regression, checkpoint saving/loading, LoRA merging for embedding extraction, and warm starts with a new head. They use synthetic data and do not download pretrained weights.

The analysis tests require only `pip install -e ".[test]"`. The optional training-backend tests additionally require `requirements-training.txt` and PyTorch. GitHub Actions runs CPU analysis checks on Windows and Linux and the tiny-backend tests on Linux. The live Actions run is the authority for remote CI status.

## Verified on a Linux GPU node

The complete experiment was rerun with ESM-2 650M from this public checkout in October 2026. The node had one NVIDIA GeForce RTX 5090 (32 GB) with driver 570.172.08. The environment was installed with the commands in [GPU.md](GPU.md): Python 3.10, PyTorch 2.11.0+cu128, cuDNN 9.19.0 and Lightning 2.6.5. All jobs ran from commit `85b0f6c`. Later commits change only documentation, tests and the comparison command, none of which enters a job signature.

- All 31 tests passed. The tiny-backend tests ran on CUDA with 16-bit mixed precision.
- Before the rerun, the archived thesis predictions were rescored with the public evaluation code. Average precision differed from the reference by up to 1.05e-6 because the stitched probabilities were not rounded to six decimals, the precision at which the thesis stored them. With that correction, all archived C3/C5 predictions reproduce their reference values within 1.1e-16. A mis-encoded `R²` label in the vendored regression plot was also corrected.
- The validation job `allo_mcsa/cond3_scale_f0_s0_100pct` stopped after 40 epochs, with best epoch 30. Its metrics file has SHA-256 `a7b9893e446abe6ed50a0bdee3376d3ba5bbaface3eb7b932876e203de921ca1`, identical to the thesis run.
- `python -m thesis_repro.pipeline all` completed all 274 GPU jobs, then the probes and the collection. All 258 fine-tuning metrics files, containing the test predictions and labels, are byte-identical to the corresponding thesis runs. The tensors in the 12 donor checkpoints and the 16 embedding files are equal to the thesis artifacts. The checkpoint and embedding files themselves are not byte-identical, so they were compared tensor by tensor.
- `python -m thesis_repro.compare` found 427 of the 450 recomputed run-level values within 1e-12 of `data/reference`. All 288 C3/C5 values, and the 12 C3/C5 references of the shuffled-label controls, agree within 1.1e-16.
- The 23 remaining differences come from linear readouts refitted on CPU and from one precision difference in the reference:
  - The one-hot readout (C1) differs by up to 2.9e-6 in Allostery average precision and by 5.7e-9 in AAV Spearman correlation. In the Allostery fold examined in detail, the selected C and the validation loss are identical; only the ranking-based average precision differs.
  - Ridge readouts on Meltome embeddings differ by up to 6.8e-7. These cover C2, C4, their shuffled-control references and SSE arms A to C.
  - The frozen shuffled-label readouts for the regression pairs differ by up to 5.9e-7.
  - The reference values of the three regression warm-start shuffled sentinels are the training backend's float32 Spearman correlations. The pipeline recomputes them in float64 from byte-identical predictions, and they differ by at most 1.8e-8.
- The summary tables in `work/report` match those regenerated from the reference values within 1.1e-16 for every C3/C5 summary and every warm-start C5−C3 difference. The largest differences elsewhere are 9.1e-7 in performance summaries, 1.0e-6 in the Meltome frozen C4−C2 difference, 1.3e-6 in the shuffled-label controls and 6.8e-7 in the SSE summaries. All 18 figures were generated.
- Sequential GPU training and embedding extraction took 86.1 h; the longest job was Meltome C3 at 100% (5.3 h). The CPU probes, one-hot readouts and collection took another 6.3 h. A training process used at most 28.1 GiB of GPU memory, measured with `nvidia-smi` every 10 s. The GPU was shared with an unrelated process using 0.7 GiB.

Bit identity was observed with the pinned environment on this GPU. Other GPU architectures, drivers or library builds can change floating-point results, and then trained models will not be byte-identical to the thesis runs. `python -m thesis_repro.compare` reports the size of such differences; evaluate them before asserting equivalence of a rerun. CPU integration tests establish that the selected execution paths work; they do not establish equivalence of a full 650M training run.
