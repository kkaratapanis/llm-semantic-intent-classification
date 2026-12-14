# Leveraging frozen LLMs for sample-efficient text classification

[![CPU tests](https://github.com/kkaratapanis/llm-semantic-intent-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/kkaratapanis/llm-semantic-intent-classification/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kkaratapanis/llm-semantic-intent-classification/blob/main/notebooks/demo_colab.ipynb)

**Applied ML case study: BANKING77 · Python · PyTorch · scikit-learn · Hugging Face Transformers**

Improve customer-intent classification when labeled data are scarce, without fine-tuning an LLM. A frozen Qwen3-4B model generates short semantic descriptions; a frozen MiniLM encoder converts each query and description into features; small multinomial logistic regressions learn the intents. Semantic features can be cached and reused when retraining the supervised heads.

| 91.21% | +3.32 pp | 12/12 | 0 |
|:---:|:---:|:---:|:---:|
| Best mean official-test accuracy (30-shot fusion) | Joint-model gain over tuned MiniLM (5-shot) | Joint model beats tuned MiniLM across configurations | Neural-network parameters updated |

**Try it:** [Open demo in Colab](https://colab.research.google.com/github/kkaratapanis/llm-semantic-intent-classification/blob/main/notebooks/demo_colab.ipynb) · [Local demo instructions](docs/demo.md) · [Results](#results-at-a-glance) · [Reproduction](#reproduce-or-inspect)

**Verified reproduction:** all 60 official-test accuracy scores reproduced exactly using the hash-verified historical embeddings (maximum discrepancy 0.00 percentage points; all final models converged). A fresh live GPU prediction using pinned Qwen and MiniLM also succeeded. See the [verification report](results/verification/verification_report.json) and [per-run accuracy comparison](results/verification/accuracy_comparison.csv).

The joint model reaches 89.76% at 20 labels per class, versus 89.58% for raw MiniLM at 30: comparable observed performance with one-third fewer labels. This is a descriptive, benchmark-specific result, not a guaranteed labeling reduction. Qwen adds inference cost; the savings are in task-specific neural training and potentially labeling, not total compute.

## Results at a glance

On the official 3,080-example BANKING77 test split, the primary joint representation improves over a separately tuned raw-text MiniLM classifier in **12/12** training configurations. Weighted log-probability fusion also improves in all 12 configurations. Both approaches use the same labeled examples as their baseline.

![Official test learning curves with standard deviation across seeds](figures/official_learning_curves.png)

**Accuracy (%), mean of seeds 42, 43, 44.** All classifier parameters were selected on training-only cross-validation before the official test was accessed.

| Labels per class | Total labels | TF-IDF | Raw MiniLM | Description MiniLM | Joint (primary) | Log fusion | Joint gain (pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 385 | 61.21 | 78.97 | 79.25 | **82.29** | 82.02 | +3.32 |
| 10 | 770 | 71.22 | 84.95 | 84.33 | 86.74 | **87.09** | +1.80 |
| 20 | 1,540 | 78.72 | 88.42 | 87.10 | 89.76 | **90.04** | +1.34 |
| 30 | 2,310 | 82.52 | 89.58 | 88.78 | 91.02 | **91.21** | +1.44 |

The joint model at 20 shots (89.76%) is slightly above the raw-embedding baseline at 30 shots (89.58%) in observed mean accuracy, using one-third fewer labeled examples. This is a descriptive comparison, not proof of statistical equivalence or a universal reduction in labeling requirements. The largest gain occurs in the 5-shot regime. The improvements do not decrease strictly monotonically.

## Interactive demonstration

Inspect real top-three predictions from the frozen-encoder baseline and, on GPU, the joint and probability-fusion models. The demo also displays the actual generated description and observed per-request processing times. It uses the frozen training subsets and hyperparameters; it does not fit or tune on the official test set.

After cloning this repository and installing an appropriate PyTorch build:

```bash
pip install -r requirements-demo.txt
python -m semantic_intent.demo --mode raw       # CPU-friendly, no Qwen
# On a CUDA GPU (T4 or better):
python -m semantic_intent.demo --mode hybrid    # Full semantic augmentation
```

The [one-cell Colab demo](https://colab.research.google.com/github/kkaratapanis/llm-semantic-intent-classification/blob/main/notebooks/demo_colab.ipynb) is a runnable alternative to local installation. Select CPU for the MiniLM baseline or a CUDA GPU for the hybrid. The default uses 10 labeled examples per class (770 total) and seed 42. No static or invented prediction scores are displayed. See [demo instructions](docs/demo.md) for setup, cache reuse and privacy.

The portable demo passed a fresh live-prediction smoke test on an NVIDIA L4 using the original verified training embeddings. For an authored fictional ATM-fee query, the raw, joint and fusion classifiers all predicted `cash_withdrawal_charge` (model scores 89.6%, 86.0% and 84.0%, respectively). This checks live inference, not general accuracy or calibration; the archived benchmark remains the evidence for performance. The temporary Gradio server launch was not confirmed in the saved output. There is no permanent hosted service.

## Architecture

```mermaid
flowchart TD
    X[Customer query] --> R[Frozen MiniLM encoder]
    X --> Q[Frozen Qwen3-4B: semantic description]
    Q --> D[Frozen MiniLM encoder]
    R --> J[Concatenate normalized embeddings]
    D --> J
    J --> L[Multinomial logistic regression]
    R --> LR[Raw logistic regression]
    D --> LD[Description logistic regression]
    LR --> F[Weighted geometric probability pool]
    LD --> F
    L --> Y[77-class probabilities]
    F --> Y
```

- Frozen `Qwen/Qwen3-4B-Instruct-2507` generates short subject, reported situation and customer goal fields. Neither gold labels, candidate labels nor labeled examples enter the generation prompt. The prompt was informed by banking-domain distinctions; this is not a claim of taxonomy-agnostic prompt design.
- Frozen `sentence-transformers/all-MiniLM-L6-v2` encodes both original text and description into L2-normalized 384-dimensional vectors. The joint vector is their concatenation divided by sqrt(2).
- A supervised multinomial logistic regression is trained on each representation. Probabilities use 3% prior smoothing. For the secondary approach, normalize `p_raw ** (1-alpha) * p_desc ** alpha` across classes. This is a geometric pool, not an assumption that the views are independent.
- No LLM or encoder weights are updated. No synthetic labeled utterances are added to the training sets.

## Evaluation protocol

BANKING77 contains 10,003 official training examples and 3,080 test examples across 77 banking intents. A group-aware split of the official training data yields 8,007 pool rows and 1,996 development rows. Exact normalized query groups do not cross this development boundary. The 5/10/20/30-shot training subsets are balanced and nested within each of three seeds. Each method uses identical subsets. The exact row-ID manifests are included.

The regularization grid is C = {0.1, 1, 10, 100}. Fusion weights range from 0 to 1 in increments of 0.1. Three-fold grouped cross-validation on the sampled training set determines the parameters by out-of-fold accuracy (ties favor smaller parameter values). The lexical baseline retains its original fixed C=1 and is not a fully tuned sparse competitor. The official test protocol and its selected parameters were frozen before official scoring. The primary comparison is joint embeddings vs. raw MiniLM; fusion is secondary. No post-test tuning is performed here.

## Reproduce or inspect

The original results are stored in `results/`. They are not rewritten by the portable runner.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m semantic_intent verify
python -m pytest -q
```

The verification and unit tests require neither model downloads nor a GPU. They check the saved experimental protocol, sample membership fingerprints, run counts, aggregate statistics, and core mathematical operations. To rerun inference, install CUDA-compatible PyTorch following the [official installation instructions](https://pytorch.org/get-started/locally/), and the additional model dependencies:

```bash
pip install -r requirements-models.txt
python -m semantic_intent reproduce --work-dir work
```

The runner downloads the official CSV files and verifies their checksums. It creates resumable description caches and embeddings, then evaluates the frozen parameters. A GPU with sufficient memory for the 4B-parameter FP16 model is recommended (T4 or better). No access to the original private notebooks or Drive is required for a fresh run. The original experiment used historical cached descriptions from a floating model revision for its first 2,766 examples; a fresh regeneration uses the later pinned revision throughout and can yield different outputs. Hardware, library versions and batching may also affect results. The portable implementation has passed automated CPU tests and a complete historical-feature replay in Colab: 12 training configurations, 60 official test evaluations and 180 metric rows including both sensitivity subsets. Every official-full accuracy matched the original exactly. This validates the refactored classifier and scoring pipeline against the saved embeddings, not a fresh regeneration of all training/test descriptions.

For exact-feature replay by someone who has the original privately retained artifacts, use the optional hash-verified cache paths. This avoids Qwen inference entirely and permits CPU execution (PyTorch still required):

```bash
python -m semantic_intent reproduce --work-dir replay \
  --historical-train-embeddings /path/to/phase4/embeddings.npz \
  --historical-test-embeddings /path/to/phase5/test_embeddings.npz
```

The original embeddings are deliberately not distributed. With `--audit-tuning`, the runner additionally reruns training-only model selection and saves its grid results without altering the frozen parameters. New evaluations go to `work/evaluation/` (or the chosen work directory).

## Cost, limitations, and interpretation

The test run generated 3,080 nonempty Qwen descriptions in **716.10 s** of logged successful batched generation on a Tesla T4 (about 4.3 prompts/s). Raw and description MiniLM embeddings took 1.63 s and 1.49 s respectively. Times exclude model loading and are not per-request latency estimates. The feature-based model reduces labeled-data requirements in the observed comparison, but adds substantial inference computation. This is not a claim of lower total compute or deployment cost.

Seven official test rows have a normalized text match somewhere in the official training dataset. Removing those rows leaves the same pattern of wins. Between zero and four test rows match each actual sampled training subset. This check does not exclude paraphrases, semantic near-duplicates, or pretraining exposure to this public benchmark. All seeds share the same test data; the error bars reflect variation in training sample selection, not independent test-set uncertainty. Development analysis was exploratory; official test evaluation was frozen, not a preregistered external study. Calibration does not uniformly improve. A broader study would compare stronger contemporary embeddings, direct LLM classification and other datasets under a matched protocol. The project is not state of the art and does not establish generalization beyond BANKING77.

See [benchmark context](docs/benchmark_context.md) for the literature comparison and [experiment notes](docs/experiment_notes.md) for the progression and audit trail.

## Repository layout

```text
semantic_intent/    reusable feature generation, classifiers, tuning, CLI
protocol/           frozen experiment and exact row-ID manifests
results/            original exported development and official test metrics
figures/            plot derived from archived official test results
docs/               benchmark context, experimental notes and attribution
tests/              CPU-only verification, mathematical and demo logic tests
notebooks/          one-cell portable Colab demonstration
docs/demo.md        live demo setup and operating instructions
```

## Data and attribution

The original dataset is [BANKING77, PolyAI](https://huggingface.co/datasets/PolyAI/banking77), declared CC BY 4.0. Please cite Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020. The runner downloads the original CSVs from the [upstream repository](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data). The distribution includes only code, row-index manifests and aggregate/per-run results; it contains no raw dataset, generated customer text, trained weights, original Kaggle data or restricted competition artifacts. The upstream datasets and models retain their own licenses. The original project code is distributed under the [MIT license](LICENSE); that license does not relicense BANKING77, model weights or other third-party materials.
