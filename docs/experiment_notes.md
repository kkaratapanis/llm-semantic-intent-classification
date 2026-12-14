# Experiment history and provenance

The exploratory study used a public banking-intent dataset to evaluate a hybrid statistical/LLM representation architecture. The original competition data, models, notebooks and predictions are not part of this distribution.

## Stages

1. Phase 1: single 10-shot CPU lexical baseline (development accuracy 68.24%).
2. Phase 2: add frozen descriptions, description TF-IDF, joint raw/description TF-IDF and a tuned raw MiniLM baseline. Joint TF-IDF improved to 79.51%; tuned raw MiniLM achieved 84.17%.
3. Phase 3: encode descriptions using MiniLM; joint features reached 86.62% and geometric fusion 86.52% on the same development split. Shuffled-description controls were exploratory misalignment stress tests, not equal-capacity causal tests or official benchmark results.
4. Phase 4: all 12 nested training configurations; joint and fusion won all 12 development comparisons. Three-fold grouped tuning performed independently for each sampled training set. The initial 10-shot development scores were reproduced exactly. `results/development/` contains the recorded runs, training-only parameter searches and summary.
5. Phase 5: freeze the Phase 4 training IDs and parameters. Generate official test features, train the same classifiers and evaluate all 60 model/configuration combinations. Additional overlap-exclusion scoring produces 180 metric rows. No final model failed to converge. `results/official/run_config.json` records completion, timing, model revisions, data and feature checksums. `protocol/frozen_protocol.json` records the original freeze and protocol hash.

6. Portfolio verification (December 2026): the portable Python implementation replayed all 12 configurations from the original hash-verified training and test embeddings. All 60 official-full accuracy values matched exactly (maximum absolute difference 0.00 percentage points), all final models converged, and 180 metric rows were produced. A separate live-prediction smoke test used the pinned MiniLM and Qwen models on an NVIDIA L4 with the original training embeddings. All three classifiers correctly predicted the intent of the authored fictional ATM-fee query. The archived output does not confirm the subsequent web-server launch. Numeric evidence is in `results/verification/`.

The original run was completed on December 9, 2026. Saved numeric results and protocol files are included verbatim; the portable Python entry point is a subsequent refactor of the executed notebook code, retaining the underlying classifier and inference routines. The verification command recomputes aggregate statistics from the archived runs, rather than running inference.

## Reproducibility boundaries

- Official data file bytes are checked via SHA-256 (train and test) and the Git blob SHA-1 (test).
- The final Qwen and MiniLM revisions are recorded in the protocol. The first 2,766 cached descriptions were produced before exact revisions were recorded; the original private cache was preserved. Regeneration cannot promise bitwise reproduction.
- Historical environment: Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, torch 2.14.1+cu130, transformers 5.24.1 (as recorded by Colab). Requirements target compatible versions rather than guaranteeing availability of every historical wheel. Use a compatible PyTorch/CUDA combination for your hardware.
- The new portable runner can use the original hash-verified embeddings (retained privately), or regenerate under pinned revisions and write separate results. The historical-feature replay establishes exact reproduction of official-full accuracies, and the separate smoke test verifies fresh single-query inference. Neither establishes full-dataset fresh-feature reproduction; the original Colab results remain the benchmark evidence.
- Archived result files are for reading and verification, not for selecting a new test-dependent architecture.

The accuracy, macro-F1, MAP@3, top-3 accuracy, negative log-likelihood and equal-width 15-bin expected calibration error are recorded. In a single-label task, MAP@3 is the mean reciprocal rank truncated at 3. The primary score includes the entire official test set. Sensitivity subsets exclude exact normalized text matches against either the sampled training set or all official train rows. Normalization uses Unicode NFKC, casefold and collapsed whitespace.
