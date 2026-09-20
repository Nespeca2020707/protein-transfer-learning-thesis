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

## Pending GPU validation

The complete experiment has not been rerun with ESM-2 650M from this public checkout. Full GPU runtime, peak memory, CUDA numerical behavior and agreement of the complete newly trained matrix with the thesis remain to be checked on the Linux node. Commands and expected artifacts are in [GPU.md](GPU.md).

The software preserves the experimental algorithms and settings, but a fresh run can vary numerically across library, BLAS and CUDA builds. The archived numerical references are included for that comparison. CPU integration tests establish that the selected execution paths work; they do not establish equivalence of a full 650M training run.
