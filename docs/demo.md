# Interactive intent classification demo

This is a runnable research prototype with real model predictions, not a static mock-up. It is separate from the frozen official test results. The default 10-shot, seed-42 configuration trains small supervised heads on 770 examples drawn from the exact saved training membership, not the test split. No neural-network weights are updated. The app accepts fictional customer requests; do not enter account details or any confidential information.

## Two ways to run

**CPU mode** uses frozen MiniLM and its trained logistic regression. It downloads BANKING77's official training CSV (checksum verified) and the pinned MiniLM revision, encodes the selected 770 training queries, and fits the classifier. It does not load Qwen. This is the inexpensive baseline, not the hybrid model.

**GPU mode** also uses Qwen3-4B to generate semantic descriptions, MiniLM to encode those descriptions, and the joint and weighted-fusion classifiers. The first fresh run generates the selected training descriptions before the server starts. These features are cached under `work/demo/`; restarting reuses a matching cache. A CUDA GPU with enough memory for the FP16 4B model (T4 or better) is recommended. With verified historical embeddings, startup avoids regeneration of the training descriptions. Live inputs still need Qwen inference in hybrid mode.

## Local installation

```bash
python -m venv .venv
source .venv/bin/activate
# First install the appropriate PyTorch build for CPU or CUDA:
# https://pytorch.org/get-started/locally/
pip install -r requirements-demo.txt
python -m semantic_intent.demo --mode raw
```

For the full comparison:

```bash
python -m semantic_intent.demo --mode hybrid
```

The app prints one real smoke prediction, then provides a local Gradio URL. Use `--smoke-only` to verify an actual prediction without launching a server. Use `--seed 42 --shots 10` to select the default explicitly; all 12 frozen configurations are available. The `--historical-train-embeddings /path/to/embeddings.npz` option checks the original Phase 4 artifact's SHA-256 and row IDs before reuse. The archive is not distributed. Fresh regeneration uses the pinned model revisions and may differ from the original observed benchmark because the first historical descriptions used an unpinned revision.

## Colab

[Open the one-cell demonstration in Google Colab](https://colab.research.google.com/github/kkaratapanis/llm-semantic-intent-classification/blob/main/notebooks/demo_colab.ipynb). The single cell automatically chooses the baseline on CPU or hybrid mode on a CUDA GPU. Use Runtime > Change runtime type to select a GPU for the full demo. The notebook downloads the repository and model dependencies. A private repository requires authorized access; do not put GitHub tokens into notebooks.

The Colab demo requests a temporary, password-protected Gradio share link. The cell prints the credentials. The URL is reachable from the internet while the session runs; share it only with intended viewers and stop the runtime when finished. This is not permanent hosting. For local execution, sharing is disabled unless explicitly requested with `--share`. The app does not write live queries or descriptions to its training feature caches. Gradio may still hold request data temporarily; only enter fictional queries.

## What the interface shows

- Original customer query and optional generated semantic description (actual Qwen output).
- Three highest-scoring banking intents for the raw MiniLM model and, when enabled, both hybrid models.
- Observed raw processing time and additional semantic processing time. These are request-level measurements, not the archived batched benchmark or an SLA.
- A manual switch to skip Qwen. This demonstrates the architectural separation, not an experimentally validated selective-inference policy.

Model scores are not calibrated guarantees, and this is not a banking service. The examples are authored fictional prompts rather than copied test records. No benchmark results are recomputed or modified by launching the app.

## Validation status

The original official experiment is complete; `python -m semantic_intent verify` audits the archived results. The portable demo's mathematical and input-validation unit tests pass locally and both UI modes have been constructed using synthetic test features. Live MiniLM and Qwen inference was verified on an NVIDIA L4 with hash-verified historical training embeddings. All three classifiers correctly identified an authored fictional ATM-fee query as `cash_withdrawal_charge`. The saved output confirms the prediction smoke test, but not the subsequent Gradio share-server launch. The complete historical-feature replay also reproduced all 60 official-full accuracy scores exactly; see [verification results](../results/verification/verification_report.json). Full regeneration of the benchmark features has not been rerun in the refactor. There is no always-on deployment yet.
