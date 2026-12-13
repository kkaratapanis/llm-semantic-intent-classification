"""Live intent-classification demo. Does not read or score the official test set."""
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass
import argparse
import json
import os
import secrets
from typing import Optional

import numpy as np

from .core import (
    CPU_THREADS, EMBEDDING_MODEL, EMBEDDING_REVISION, FROZEN, MAX_NEW_TOKENS,
    QWEN_MODEL, QWEN_REVISION, QWEN_PRECISION, SEEDS, SHOTS,
    chat_messages, encode_sentences, fit_prob, joint_features, load_official,
    log_pool, predict_prob,
)
from .runner import PROTOCOL, features, get_trials, read_json, validated_embeddings

# Authored synthetic customer requests, not records copied from the benchmark.
EXAMPLES = [
    ["I withdrew cash from an ATM and noticed an extra withdrawal fee."],
    ["The money I added to my balance yesterday is still pending."],
    ["My card payment was declined even though my balance is sufficient."],
    ["The refund from a shop has not appeared in my account."],
    ["I ordered a new physical card and would like to know when it will arrive."],
]
MAX_QUERY_CHARS = 1000


def checked_query(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Enter a fictional customer query.")
    value = value.strip()
    if len(value) > MAX_QUERY_CHARS:
        raise ValueError(f"Use at most {MAX_QUERY_CHARS} characters.")
    return value


@dataclass
class Heads:
    labels: list
    raw: tuple
    description: Optional[tuple]
    joint: Optional[tuple]
    alpha: float


def fit_heads(raw, desc, labels, targets, seed=42, shots=10):
    """Train only the small supervised heads with the preselected parameters."""
    c_raw, c_desc, c_joint, alpha, _ = FROZEN[seed, shots]
    def fit(x, c):
        clf, prior, converged = fit_prob(x, targets, c, labels)
        if not converged:
            raise RuntimeError("Demo classifier did not converge.")
        return clf, prior
    raw_head = fit(raw, c_raw)
    if desc is None:
        return Heads(list(labels), raw_head, None, None, alpha)
    return Heads(list(labels), raw_head, fit(desc, c_desc),
                 fit(joint_features(raw, desc), c_joint), alpha)


class LiveFeatures:
    """Load only pinned pretrained models. Live queries never enter a disk cache."""
    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        self.encoder = self.encoder_tokenizer = None
        self.qwen = self.qwen_tokenizer = None

    def embed(self, texts):
        if self.encoder is None:
            from transformers import AutoTokenizer, AutoModel
            self.encoder_tokenizer = AutoTokenizer.from_pretrained(
                EMBEDDING_MODEL, revision=EMBEDDING_REVISION)
            self.encoder = AutoModel.from_pretrained(
                EMBEDDING_MODEL, revision=EMBEDDING_REVISION).to(self.device).eval()
        return encode_sentences(list(texts), self.encoder_tokenizer,
                                self.encoder, self.torch)

    def describe(self, text):
        if self.device != "cuda":
            raise RuntimeError("Live hybrid mode requires a CUDA GPU.")
        if self.qwen is None:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.qwen_tokenizer = AutoTokenizer.from_pretrained(
                QWEN_MODEL, revision=QWEN_REVISION, padding_side="left")
            self.qwen_tokenizer.padding_side = "left"
            if self.qwen_tokenizer.pad_token_id is None:
                self.qwen_tokenizer.pad_token = self.qwen_tokenizer.eos_token
            self.qwen = AutoModelForCausalLM.from_pretrained(
                QWEN_MODEL, revision=QWEN_REVISION, torch_dtype=self.torch.float16,
                device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
        tok = self.qwen_tokenizer
        prompt = tok.apply_chat_template(chat_messages(text), tokenize=False,
                                         add_generation_prompt=True)
        inputs = tok([prompt], return_tensors="pt", truncation=True,
                     max_length=768, add_special_tokens=False).to(self.qwen.device)
        with self.torch.inference_mode():
            output = self.qwen.generate(
                **inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tok.pad_token_id, temperature=None, top_p=None,
                top_k=None, use_cache=True)
        result = tok.decode(output[0, inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True).strip()
        if not result:
            raise RuntimeError("The frozen LLM returned an empty description; try again.")
        return result


class DemoEngine:
    def __init__(self, heads, extractor, seed, shots, provenance):
        self.heads, self.extractor = heads, extractor
        self.seed, self.shots, self.provenance = seed, shots, provenance

    @property
    def hybrid(self):
        return self.heads.joint is not None

    def classify(self, text, use_hybrid=True):
        """Real predictions; no persistence or test-set-dependent decisions."""
        text = checked_query(text)
        t0 = perf_counter()
        raw = self.extractor.embed([text])
        pr = predict_prob(*self.heads.raw, raw)
        raw_seconds = perf_counter() - t0
        result = {"raw": pr[0], "description": None, "joint": None,
                  "fusion": None, "raw_seconds": raw_seconds,
                  "extra_seconds": None}
        if self.hybrid and use_hybrid:
            t1 = perf_counter()
            description = self.extractor.describe(text)
            desc = self.extractor.embed([description])
            pd = predict_prob(*self.heads.description, desc)
            pj = predict_prob(*self.heads.joint, joint_features(raw, desc))
            pf = log_pool(pr, pd, self.heads.alpha)
            result.update(description=description, joint=pj[0], fusion=pf[0],
                          extra_seconds=perf_counter()-t1)
        return result

    def scores(self, p):
        if p is None:
            return None
        return {name.replace("_", " "): float(score)
                for name, score in zip(self.heads.labels, p)}


def build_demo(mode="raw", seed=42, shots=10, work_dir=Path("work/demo"),
               historical_train_embeddings=None):
    """Use verified training membership only; select no parameters on test data."""
    if mode not in ("raw", "hybrid"):
        raise ValueError("mode must be raw or hybrid")
    import torch
    torch.set_num_threads(CPU_THREADS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if mode == "hybrid" and device != "cuda":
        raise RuntimeError("Select a GPU runtime for hybrid mode, or use --mode raw.")
    work = Path(work_dir).resolve()
    train, _ = load_official("train", work / "data")
    trials, all_rows, labels = get_trials(train)
    tr = trials[seed, shots]
    live = LiveFeatures(torch, device)
    desc = None
    if historical_train_embeddings:
        frozen = read_json(PROTOCOL / "frozen_protocol.json")["protocol"]
        a, b = validated_embeddings(historical_train_embeddings,
                                    all_rows[["row_id", "text"]],
                                    frozen["training_embeddings_sha256"])
        pos = {int(r): i for i, r in enumerate(all_rows.row_id)}
        idx = [pos[int(r)] for r in tr.row_id]
        raw = a[idx]
        if mode == "hybrid":
            desc = b[idx]
        provenance = "Verified historical training embeddings; pinned live encoders"
    elif mode == "hybrid":
        raw, desc = features(tr[["row_id", "text"]],
                             work / f"train-{seed}-{shots}", torch)
        provenance = "Fresh pinned-model training features; may differ from archived scores"
    else:
        raw = live.embed(tr.text.tolist())
        provenance = "Fresh raw MiniLM training features"
    heads = fit_heads(raw, desc, labels, tr.label, seed, shots)
    return DemoEngine(heads, live, seed, shots, provenance)


def smoke_prediction(engine):
    """One authored input: verify real inference and show top predictions."""
    q = EXAMPLES[0][0]
    r = engine.classify(q)
    print("\nLIVE DEMO SMOKE TEST\nQuery:", q, flush=True)
    if r["description"] is not None:
        print("Generated description:", r["description"], flush=True)
    for key in ("raw", "joint", "fusion"):
        if r[key] is not None:
            ranks = sorted(engine.scores(r[key]).items(), key=lambda x: -x[1])[:3]
            print(f"{key}: " + "; ".join(f"{k} ({100*p:.1f}%)" for k,p in ranks), flush=True)
    print(f"Warm-up raw: {r['raw_seconds']:.3f} s; hybrid extra: {r['extra_seconds']}", flush=True)
    return r


def create_app(engine):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr
    with gr.Blocks(title="Semantic Intent Classifier", analytics_enabled=False) as app:
        gr.Markdown("# Banking intent classification\n"
                    "**Frozen language models. Lightweight supervised learning.**\n\n"
                    "Enter a fictional customer query and inspect real model predictions. "
                    "This is a research demonstration, not a banking service. Do not enter "
                    "personal, financial or confidential information. Scores are model probabilities, "
                    "not calibrated guarantees.")
        gr.Markdown(f"**77 intents · {engine.shots} labels per class ({77*engine.shots:,} total) · "
                    f"seed {engine.seed}**  \n{engine.provenance}. "
                    "No test queries used to fit the demo.")
        query = gr.Textbox(label="Customer query (fictional)", lines=3,
                           placeholder="I have a question about a card payment...", max_lines=6)
        if engine.hybrid:
            use_hybrid = gr.Checkbox(value=True, label="Generate Qwen description and compare hybrid models")
        else:
            use_hybrid = gr.State(False)
            gr.Markdown("**CPU-friendly baseline mode.** Enable hybrid mode on a GPU to compare Qwen features.")
        button = gr.Button("Classify intent", variant="primary")
        with gr.Row():
            raw = gr.Label(label="MiniLM baseline · top 3", num_top_classes=3)
            if engine.hybrid:
                joint = gr.Label(label="Joint embeddings · top 3", num_top_classes=3)
                fusion = gr.Label(label="Probability fusion · top 3", num_top_classes=3)
        if engine.hybrid:
            description = gr.Textbox(label="Qwen semantic description", interactive=False, lines=3)
        timing = gr.Textbox(label="Observed processing time (seconds)", interactive=False)
        gr.Examples(EXAMPLES, inputs=query, cache_examples=False,
                    label="Try a fictional query")
        gr.Markdown("Model loading may affect the first request. Timings shown are local per-request measurements; "
                    "they are not the archived batched benchmark. Skipping Qwen produces the raw baseline only, "
                    "not an evaluated selective-inference method.")
        def predict(text, hybrid):
            try:
                r = engine.classify(text, hybrid)
            except (ValueError, RuntimeError) as exc:
                raise gr.Error(str(exc)) from exc
            t = f"Raw encoding + classifier: {r['raw_seconds']:.3f} s"
            if r["extra_seconds"] is not None:
                t += f" | Additional Qwen + hybrid computation: {r['extra_seconds']:.3f} s"
            if engine.hybrid:
                return (engine.scores(r["raw"]), engine.scores(r["joint"]),
                        engine.scores(r["fusion"]), r["description"] or "Qwen not invoked.", t)
            return engine.scores(r["raw"]), t
        outputs = [raw, joint, fusion, description, timing] if engine.hybrid else [raw, timing]
        button.click(predict, inputs=[query, use_hybrid], outputs=outputs,
                     concurrency_limit=1, api_name=False)
        query.submit(predict, inputs=[query, use_hybrid], outputs=outputs,
                     concurrency_limit=1, api_name=False)
    return app.queue(default_concurrency_limit=1, max_size=8)


def launch_app(engine, share=False):
    app = create_app(engine)
    auth = None
    if share:
        auth = ("portfolio", secrets.token_urlsafe(12))
        print("Temporary shared link: password-protected. Only share with intended viewers.", flush=True)
        print("Username:", auth[0], " Password:", auth[1], flush=True)
    return app.launch(share=share, auth=auth, inline=not share, show_error=False,
                      server_name="127.0.0.1", enable_monitoring=False,
                      blocked_paths=["/content/drive"] if Path("/content/drive").exists() else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["raw", "hybrid"], default="raw")
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    p.add_argument("--shots", type=int, choices=SHOTS, default=10)
    p.add_argument("--work-dir", type=Path, default=Path("work/demo"))
    p.add_argument("--historical-train-embeddings", type=Path)
    p.add_argument("--share", action="store_true", help="Opt in to a temporary password-protected Gradio link")
    p.add_argument("--smoke-only", action="store_true", help="Run one real prediction without opening a server")
    a = p.parse_args()
    engine = build_demo(a.mode, a.seed, a.shots, a.work_dir, a.historical_train_embeddings)
    smoke_prediction(engine)
    if not a.smoke_only:
        launch_app(engine, a.share)


if __name__ == "__main__":
    main()
