# Final experimental protocol

`configs/experiment.json` is the executable experiment manifest. Every training or embedding job comes from the saved arguments of a selected final run. Its `source_sha256` identifies that run's metadata in the private source archive. Absolute machine paths have been replaced by explicit job dependencies. The final input CSVs retain their original row order, labels, sequences and split columns byte for byte after decompression.

## Training

The backbone is `facebook/esm2_t33_650M_UR50D`, pinned to revision `08e4846e537177426273712802403f7ba8261b6c`. This public revision dates to March 2023. Source run metadata recorded the model name; they did not record a model-revision checksum.

LoRA has rank 8, alpha 16 and dropout 0.1, with no bias training. It targets query, key and value projections in every transformer layer. The task head is linear. Backbone dropout is disabled before LoRA is inserted. The pretrained backbone is frozen, while adapters and the active head are trained. Warm starts load the donor backbone and adapters and initialize a new target head.

| Head configuration | Epoch cap | Batch | Accumulation | Patience | Weight decay | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Allostery target | 60 | 4 | 8 | 10 | 0 | Weighted cross-entropy [1, 30] |
| MCSA target | 60 | 4 | 1 | 6 | 0 | Weighted cross-entropy [1, 30] |
| Regression target | 60 | 4 | 1 | 10 | 0 | MSE |
| MCSA donor | 120 | 4 | 8 | 10 | 0 | Weighted cross-entropy [1, 30] |
| SS3 donor | 20 | 4 | 1 | 3 | 0.01 | Cross-entropy |
| Meltome donor | 15 | 4 | 1 | 5 | 0.01 | MSE |

All configurations use Adam with nominal learning rate 0.0001 and seed 42. The backend's `ConstantLR` scheduler is preserved, including its default factor and duration; a false `scheduler` configuration flag does not remove this implementation detail. Early stopping and best-checkpoint selection monitor validation loss. Training uses one GPU and 16-bit mixed precision. Label conversion to float16 is preserved, including the rounding of regression targets used in evaluation. CPU backend tests promote the rounded labels to float32 for CPU MSE backpropagation.

Classification uses overlapping protein windows with masked padding. Evaluation of C3, C5 and the shuffled warm-start sentinels averages positive-class probabilities at matching biological coordinates and rounds the averages to six decimals before calculating average precision. The rounding reproduces the precision at which the thesis stored its stitched probabilities; without it, identical predictions give average precision values that differ from the reference by up to 1e-6. The frozen readouts and SSE probes use unrounded probabilities, as in the thesis. Regression uses Spearman correlation computed from the stored predictions and the labels actually passed to the model. Protein embeddings use the original mean-pooling implementation, including its special-token and padding behavior.

## Frozen readouts and SSE

C1 is one-hot encoding of sequence characters. Token classification uses one row per residue. Regression uses sparse positional encoding with `-` padding. C1 is not standardized. C2 and C4 are exactly SSE arms A and C. All embedding and logit probes fit `StandardScaler` on the training partition only.

Classification uses weighted L2 logistic regression, LBFGS, 2,000 maximum iterations and tolerance 1e-6. The C grid is 1e5 through 1e-10 in descending decades. Extensions to 1e6, 1e7 and 1e8 are allowed only while the selected value remains at the upper boundary. Within 1e-8 of the minimum validation weighted log-loss, the smallest C is selected. Nonconvergence and a final boundary solution stop evaluation.

Regression uses Ridge with LSQR and tolerance 1e-8. The alpha grid is 1e-8 through 1e5. Within 1e-8 of the minimum validation MSE, the largest alpha is selected. A boundary solution stops evaluation.

SSE A uses pretrained embeddings; B concatenates those embeddings and raw donor logits; C uses adapted embeddings; D uses only raw donor logits. Donor logits are computed by applying the trained donor head to the donor-adapted embeddings. Shuffled-label probes use the exact archived donor-label permutations. The same target split and solver rules are used in each comparison.

## Selection and statistics

There are 240 unique main C3/C5 training runs, 12 donor fits (six true and six shuffled), six shuffled warm-start sentinels and 16 embedding extractions: 274 GPU jobs. Reused target baselines are included once in the job graph. The published comparison table has 342 rows because baseline results appear in each relevant task pair.

Classification has five folds, with 5/3/1 subset draws per fold at 20%/50%/100%. Regression uses one split and one draw per fraction. Fold is the independent unit for classification differences: subset differences are averaged within fold before computing SD and Student-t intervals. Regression has no replication-based confidence interval. Shuffled sentinels are individual runs. SSE has 18 units and 72 probes.

The controls are exploratory. SSE tests linear predictive sufficiency and does not establish a causal mechanism.

## Backend selection

`vendor/plmfit` contains the ESM, LoRA, linear-head, training, embedding and supporting code needed by this protocol. It is derived from the modified PLMFit sources collected with source commit `dce813dfe5f449da18f6dfd0e483682253b7298b`, not from an unmodified upstream installation. Code comments and docstrings are removed. Non-ESM model families, alternative heads and unused loss implementations are excluded. Logging is local; temporary checkpoint paths are portable. Exceptions propagate to the pipeline, and successful jobs require expected artifacts and hash records.
