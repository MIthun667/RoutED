#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
llm_zeroshot_eval_multi.py

Zero-shot LLM baseline for multi-label emotion detection (English + Chinese datasets supported).

Fixes included (based on your script issues):
1) Fast + safe label indexing (lab2idx dict; no labels.index() inside loop)
2) Robust generation kwargs (never passes temperature/top_p=None)
3) Robust decoding (decode ONLY generated tokens by slicing with input length)
4) Stronger prompt constraints (force exact English label names; discourage explanations)
5) Optional alias handling + stricter parsing
6) Better RL/AP scoring option:
   - score_mode=proxy  : fixed pseudo-scores (pos=0.9, neg=0.1)  [fast, but proxy]
   - score_mode=logprob: REAL per-label scores via log P(yes) - log P(no) for each label  [slower, but meaningful RL/AP]
7) Cleaner GPU cleanup (gc.collect + empty_cache)
8) tqdm progress bars (models + batches + optional label-scoring batches)

Metrics reported:
- HL (Hamming Loss) ↓
- RL (Ranking Loss) ↓
- miF1 (micro-F1) ↑
- maF1 (macro-F1) ↑
- AP (macro avg precision) ↑

Data formats:
- CSV: auto-detects text_col and label_cols if not provided
- TXT: text<TAB>label1,label2,... or text|||label1,label2,...

Recommended:
- Use --score_mode logprob for publishable RL/AP.
- Use --batch_size 1 for large models if VRAM is tight.
"""

from __future__ import annotations

import os
import re
import json
import time
import gc
import argparse
from typing import List, Dict, Tuple, Optional

import numpy as np
from tqdm import tqdm


# -------------------------
# Label + prompt utils
# -------------------------

def normalize_label(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z_]+", "", s)
    return s


def is_chinese_labelset(labels: List[str]) -> bool:
    canon = [normalize_label(x) for x in labels]
    zh = set(map(normalize_label, ["Joy", "Hate", "Love", "Sorrow", "Anxiety", "Surprise", "Anger", "Expect"]))
    return set(canon) == zh


EN_LIST_PROMPT = """You are an emotion analysis system.

Task:
Given a tweet, select ALL emotions expressed from the allowed set.

Allowed emotions (use these exact names):
{label_list}

Rules:
- Output ONLY a comma-separated list of labels from the allowed set.
- Do NOT output explanations.
- If none apply, output exactly: none

Tweet:
\"\"\"{text}\"\"\"
"""

ZH_LIST_PROMPT = """你是一个情绪识别系统。

任务：
阅读下面的文本，并从给定集合中选择文本表达的所有情绪。

可选情绪标签（必须使用这些英文标签名，完全一致）：
{label_list}

规则：
- 只输出逗号分隔的标签，不要解释
- 如果没有情绪，输出：none

文本：
\"\"\"{text}\"\"\"
"""


EN_YN_PROMPT = """You are an emotion analysis system.

Question:
Does the following tweet express the emotion "{label}"?

Answer strictly with one token: yes or no.

Tweet:
\"\"\"{text}\"\"\"

Answer:
"""

ZH_YN_PROMPT = """你是一个情绪识别系统。

问题：
下面的文本是否表达了情绪“{label}”？（注意：标签名是英文）

只能回答一个词：yes 或 no。

文本：
\"\"\"{text}\"\"\"

Answer:
"""


def build_list_prompt(text: str, labels: List[str]) -> str:
    label_list = ", ".join(labels)
    if is_chinese_labelset(labels):
        return ZH_LIST_PROMPT.format(label_list=label_list, text=text)
    return EN_LIST_PROMPT.format(label_list=label_list, text=text)


def build_yesno_prompt(text: str, label: str, labels: List[str]) -> str:
    # labels passed only for dataset language detection
    if is_chinese_labelset(labels):
        return ZH_YN_PROMPT.format(label=label, text=text)
    return EN_YN_PROMPT.format(label=label, text=text)


def parse_llm_output(output: str, canonical_labels: List[str]) -> List[str]:
    """
    Parses comma-separated labels from generation.
    Returns canonical labels in the given label list order.

    Notes:
    - We intentionally match only the allowed English labels.
    - If the model outputs other words, they are ignored.
    """
    out = (output or "").strip()
    if not out:
        return []

    # often the answer is on the last non-empty line
    lines = [x.strip() for x in out.splitlines() if x.strip()]
    out = lines[-1] if lines else out

    out = re.sub(r"^answer\s*:\s*", "", out, flags=re.IGNORECASE).strip()
    out_low = out.lower().strip()

    if out_low == "none" or out_low.startswith("none"):
        return []

    parts = re.split(r",|;|/|\band\b|，|、", out)
    norm2canon = {normalize_label(l): l for l in canonical_labels}

    preds = []
    seen = set()
    for p in parts:
        n = normalize_label(p)
        if not n:
            continue
        if n in norm2canon and n not in seen:
            preds.append(norm2canon[n])
            seen.add(n)

    return preds


def sanitize_filename(s: str) -> str:
    s = s.replace("/", "__")
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", s)
    return s


# -------------------------
# Data loaders
# -------------------------

def _pick_text_col(df_cols: List[str], user_text_col: Optional[str]) -> str:
    if user_text_col:
        if user_text_col in df_cols:
            return user_text_col
        raise ValueError(f"text_col='{user_text_col}' not found. Columns={df_cols}")

    candidates = ["Tweet", "tweet", "text", "Text", "sentence", "content", "utterance"]
    for c in candidates:
        if c in df_cols:
            return c

    raise ValueError(
        "Could not auto-detect text column. Please pass --text_col. "
        f"Columns={df_cols}"
    )


def _is_binaryish(col_values: np.ndarray) -> bool:
    """
    Accepts:
      - ints {0,1}
      - strings '0','1'
      - floats {0.0,1.0}
    Rejects continuous columns.
    """
    v = col_values
    if np.issubdtype(v.dtype, np.floating):
        v = v[~np.isnan(v)]
    if v.size == 0:
        return False
    try:
        vv = v.astype(float)
    except Exception:
        return False
    uniq = np.unique(vv)
    uniq = uniq[~np.isnan(uniq)] if np.issubdtype(uniq.dtype, np.floating) else uniq
    if uniq.size == 0:
        return False
    return set(uniq.tolist()).issubset({0.0, 1.0})


def load_csv_autodetect(path: str,
                        user_text_col: Optional[str],
                        user_label_cols: Optional[List[str]]) -> Tuple[List[str], np.ndarray, List[str], str]:
    import pandas as pd
    df = pd.read_csv(path)

    cols = list(df.columns)
    text_col = _pick_text_col(cols, user_text_col)

    if user_label_cols and len(user_label_cols) > 0:
        missing = [c for c in user_label_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing label columns in CSV: {missing}")
        label_cols = user_label_cols
    else:
        label_cols = []
        for c in cols:
            if c == text_col:
                continue
            try:
                vals = pd.to_numeric(df[c], errors="coerce").to_numpy()
            except Exception:
                continue
            if _is_binaryish(vals):
                label_cols.append(c)
        if not label_cols:
            raise ValueError(
                "Could not auto-detect label columns. Please pass --label_cols. "
                f"Columns={cols}"
            )

    texts = df[text_col].astype(str).tolist()
    Y = df[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int).to_numpy()
    return texts, Y, label_cols, text_col


def load_txt(path: str, labels: List[str]) -> Tuple[List[str], np.ndarray, List[str]]:
    label_set_norm = set(normalize_label(x) for x in labels)
    norm2idx = {normalize_label(l): i for i, l in enumerate(labels)}

    texts = []
    Ys = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue

            if "\t" in line:
                text, labstr = line.split("\t", 1)
            elif "|||" in line:
                text, labstr = line.split("|||", 1)
            else:
                text, labstr = line, ""

            text = text.strip()
            labstr = (labstr or "").strip()

            y = np.zeros(len(labels), dtype=int)
            if labstr:
                for p in labstr.split(","):
                    n = normalize_label(p)
                    if n in label_set_norm:
                        y[norm2idx[n]] = 1

            texts.append(text)
            Ys.append(y)

    Y = np.vstack(Ys) if Ys else np.zeros((0, len(labels)), dtype=int)
    return texts, Y, labels


# -------------------------
# Metrics
# -------------------------

def compute_f1(Y_true: np.ndarray, Y_pred: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import f1_score
    macro = float(f1_score(Y_true, Y_pred, average="macro", zero_division=0))
    micro = float(f1_score(Y_true, Y_pred, average="micro", zero_division=0))
    return {"macro_f1": macro, "micro_f1": micro}


def hamming_loss(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    return float(np.mean(Y_true != Y_pred))


def ranking_loss(Y_true: np.ndarray, Y_score: np.ndarray) -> float:
    # pairwise ranking loss: fraction of mis-ordered pos/neg label pairs
    losses = []
    for i in range(Y_true.shape[0]):
        pos = np.where(Y_true[i] == 1)[0]
        neg = np.where(Y_true[i] == 0)[0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        total = 0
        wrong = 0
        sp = Y_score[i, pos]
        sn = Y_score[i, neg]
        # vectorized pairwise compare
        # wrong when pos_score <= neg_score
        # count all pairs
        total = sp.size * sn.size
        wrong = int(np.sum(sp.reshape(-1, 1) <= sn.reshape(1, -1)))
        losses.append(wrong / total)
    return float(np.mean(losses)) if losses else 0.0


def average_precision_macro(Y_true: np.ndarray, Y_score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    aps = []
    for j in range(Y_true.shape[1]):
        if len(np.unique(Y_true[:, j])) < 2:
            continue
        aps.append(average_precision_score(Y_true[:, j], Y_score[:, j]))
    return float(np.mean(aps)) if aps else 0.0


# -------------------------
# Model loading + inference
# -------------------------

def set_transformers_quiet():
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass


def load_model_and_tokenizer(model_id: str, load_4bit: bool, load_8bit: bool, dtype: str):
    """
    Uses BitsAndBytesConfig to avoid deprecated load_in_4bit/load_in_8bit flags.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    torch_dtype = None
    if dtype.lower() == "bf16":
        torch_dtype = torch.bfloat16
    elif dtype.lower() == "fp16":
        torch_dtype = torch.float16
    elif dtype.lower() == "fp32":
        torch_dtype = torch.float32

    if load_4bit and load_8bit:
        raise ValueError("Choose only one: --load_4bit or --load_8bit")

    quant_config = None
    if load_4bit or load_8bit:
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
        except Exception as e:
            raise RuntimeError("bitsandbytes not available but quantization was requested.") from e

        if load_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype or torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

    kwargs = dict(device_map="auto", trust_remote_code=True)
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tok


def generate_only_continuation(model, tok, prompts: List[str], max_new_tokens: int, temperature: float, top_p: float):
    """
    Robust generation:
    - Never passes temperature/top_p=None
    - Decodes ONLY generated tokens (slice by input length)
    """
    import torch

    inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = (temperature is not None and temperature > 0.0)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    with torch.no_grad():
        gen = model.generate(**inputs, **gen_kwargs)

    # slice off prompt tokens
    input_len = inputs["input_ids"].shape[1]
    gen_only = gen[:, input_len:]
    decoded = tok.batch_decode(gen_only, skip_special_tokens=True)
    return [d.strip() for d in decoded]


def _tokenize_no_special(tok, s: str) -> List[int]:
    return tok.encode(s, add_special_tokens=False)


def sequence_logprob(model, input_ids, attention_mask, candidate_ids: List[int]) -> float:
    """
    Teacher-forced logprob of candidate token sequence appended after the prompt.
    Returns sum log p(tokens).
    """
    import torch
    # build full ids: [prompt_ids + candidate_ids]
    cand = torch.tensor(candidate_ids, dtype=torch.long, device=input_ids.device).unsqueeze(0)
    full_ids = torch.cat([input_ids, cand], dim=1)
    full_attn = torch.cat([attention_mask, torch.ones_like(cand)], dim=1)

    with torch.no_grad():
        out = model(input_ids=full_ids, attention_mask=full_attn)
        logits = out.logits  # [1, T, V]

    # logits at positions predicting candidate tokens:
    # token t is predicted by logits at t-1
    start = input_ids.shape[1]
    logp = 0.0
    for i, tok_id in enumerate(candidate_ids):
        pos = start + i  # position of token in full_ids
        pred_logits = logits[0, pos - 1, :]
        lp = float(torch.log_softmax(pred_logits, dim=-1)[tok_id].item())
        logp += lp
    return logp


def score_yesno_logprob_batch(model, tok, prompts: List[str]) -> np.ndarray:
    """
    Computes score = sigmoid(logp_yes - logp_no) for each prompt.
    We score the completion " yes" vs " no" (and fall back to "yes"/"no" if needed),
    using teacher forcing logprob for robust multi-token tokenizers.
    """
    import torch

    inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    # candidate token sequences (try space-leading first)
    yes_ids = _tokenize_no_special(tok, " yes")
    no_ids = _tokenize_no_special(tok, " no")
    if len(yes_ids) == 0 or len(no_ids) == 0:
        yes_ids = _tokenize_no_special(tok, "yes")
        no_ids = _tokenize_no_special(tok, "no")

    scores = []
    for b in range(input_ids.shape[0]):
        pid = input_ids[b:b+1]
        pam = attention_mask[b:b+1]
        lp_yes = sequence_logprob(model, pid, pam, yes_ids)
        lp_no = sequence_logprob(model, pid, pam, no_ids)
        diff = lp_yes - lp_no
        # sigmoid
        s = 1.0 / (1.0 + np.exp(-diff))
        scores.append(s)

    return np.array(scores, dtype=float)


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--fmt", choices=["csv", "txt"], required=True)

    ap.add_argument("--text_col", type=str, default=None)
    ap.add_argument("--label_cols", nargs="*", default=None,
                    help="CSV: label columns (0/1). If omitted, auto-detect.")
    ap.add_argument("--labels", nargs="*", default=None,
                    help="TXT: label list in order (required for fmt=txt)")

    ap.add_argument("--models", nargs="+", required=True, help="HF model IDs")
    ap.add_argument("--outdir", type=str, required=True)

    ap.add_argument("--max_samples", type=int, default=0, help="0=all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=1)

    # Generation mode (list prompt)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)

    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--load_8bit", action="store_true")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])

    # Scoring for RL/AP
    ap.add_argument("--score_mode", choices=["proxy", "logprob"], default="logprob",
                    help="proxy: fixed scores; logprob: yes/no logprob per label (recommended).")
    ap.add_argument("--thr", type=float, default=0.5,
                    help="Threshold for predicting label from score (logprob mode).")

    ap.add_argument("--score_pos", type=float, default=0.9, help="proxy-score for predicted labels")
    ap.add_argument("--score_neg", type=float, default=0.1, help="proxy-score for non-predicted labels")

    ap.add_argument("--save_samples", type=int, default=50, help="Save up to N debug generations")

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_transformers_quiet()

    # Load dataset
    if args.fmt == "csv":
        texts, Y_true, labels, text_col_used = load_csv_autodetect(args.data, args.text_col, args.label_cols)
        print(f"[data] CSV loaded. text_col='{text_col_used}' | labels={labels}")
    else:
        if not args.labels:
            raise ValueError("--labels is required for fmt=txt")
        texts, Y_true, labels = load_txt(args.data, args.labels)
        print(f"[data] TXT loaded. labels={labels}")

    if len(texts) != Y_true.shape[0]:
        raise RuntimeError("Data length mismatch: texts vs Y_true.")

    # Subsample
    if args.max_samples and args.max_samples > 0:
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(texts))[:args.max_samples]
        texts = [texts[i] for i in idx]
        Y_true = Y_true[idx]

    # Precompute mapping
    lab2idx = {l: i for i, l in enumerate(labels)}

    all_results = []

    for model_id in tqdm(args.models, desc="Models", unit="model"):
        print("\n==============================")
        print(f"[MODEL] {model_id}")
        print("==============================")

        t0 = time.time()
        model, tok = load_model_and_tokenizer(model_id, args.load_4bit, args.load_8bit, args.dtype)

        # outputs
        Y_pred = np.zeros_like(Y_true, dtype=int)
        Y_score = np.full_like(Y_true, args.score_neg, dtype=float)

        samples_debug = []

        num_batches = (len(texts) + args.batch_size - 1) // args.batch_size
        pbar = tqdm(
            range(0, len(texts), args.batch_size),
            total=num_batches,
            desc=f"Batches ({sanitize_filename(model_id)})",
            unit="batch",
            leave=False
        )

        if args.score_mode == "proxy":
            # Use list-style generation to get predicted labels.
            for i in pbar:
                batch_texts = texts[i:i + args.batch_size]
                prompts = [build_list_prompt(t, labels) for t in batch_texts]

                outs = generate_only_continuation(
                    model, tok, prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p
                )

                for j, out in enumerate(outs):
                    pred_labels = parse_llm_output(out, labels)
                    for lab in pred_labels:
                        k = lab2idx.get(lab, None)
                        if k is None:
                            continue
                        Y_pred[i + j, k] = 1
                        Y_score[i + j, k] = args.score_pos

                    if len(samples_debug) < args.save_samples:
                        samples_debug.append({
                            "text": batch_texts[j],
                            "prompt": prompts[j],
                            "gen": out,
                            "pred": pred_labels
                        })

                pbar.set_postfix(n=min(i + args.batch_size, len(texts)))

        else:
            # logprob mode: score each label via yes/no logprob.
            # This produces meaningful RL/AP scores.
            for i in pbar:
                batch_texts = texts[i:i + args.batch_size]

                # for each label, build yes/no prompts for the entire batch, score, fill Y_score
                # We keep an inner tqdm optionally (leave=False to avoid spam)
                for lab in labels:
                    yn_prompts = [build_yesno_prompt(t, lab, labels) for t in batch_texts]
                    s = score_yesno_logprob_batch(model, tok, yn_prompts)  # shape [B]
                    k = lab2idx[lab]
                    Y_score[i:i + len(batch_texts), k] = s

                # threshold
                batch_scores = Y_score[i:i + len(batch_texts), :]
                batch_pred = (batch_scores >= args.thr).astype(int)
                Y_pred[i:i + len(batch_texts), :] = batch_pred

                # optional debug: also generate list output for a few examples (helps paper discussion)
                if len(samples_debug) < args.save_samples:
                    # do a small generation for first few samples in this batch
                    need = args.save_samples - len(samples_debug)
                    sub_texts = batch_texts[:need]
                    sub_prompts = [build_list_prompt(t, labels) for t in sub_texts]
                    sub_outs = generate_only_continuation(
                        model, tok, sub_prompts,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p
                    )
                    for tt, pp, oo in zip(sub_texts, sub_prompts, sub_outs):
                        samples_debug.append({
                            "text": tt,
                            "prompt": pp,
                            "gen": oo,
                            "parsed_pred": parse_llm_output(oo, labels)
                        })

                pbar.set_postfix(n=min(i + args.batch_size, len(texts)))

        f1s = compute_f1(Y_true, Y_pred)
        HL = hamming_loss(Y_true, Y_pred)
        RL = ranking_loss(Y_true, Y_score)
        APm = average_precision_macro(Y_true, Y_score)
        runtime = time.time() - t0

        result = {
            "model": model_id,
            "data": args.data,
            "fmt": args.fmt,
            "n": int(len(texts)),
            "labels": labels,
            "score_mode": args.score_mode,
            "metrics": {
                "HL": HL,
                "RL": RL,
                "miF1": f1s["micro_f1"],
                "maF1": f1s["macro_f1"],
                "AP": APm
            },
            "gen": {
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p
            },
            "logprob_scoring": {
                "thr": args.thr
            } if args.score_mode == "logprob" else None,
            "proxy_scoring": {
                "score_pos": args.score_pos,
                "score_neg": args.score_neg
            } if args.score_mode == "proxy" else None,
            "runtime_sec": float(runtime),
            "quant": ("4bit" if args.load_4bit else ("8bit" if args.load_8bit else "none")),
            "dtype": args.dtype,
        }

        out_json = os.path.join(args.outdir, sanitize_filename(model_id) + ".json")
        out_dbg = os.path.join(args.outdir, sanitize_filename(model_id) + "_samples.json")

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        with open(out_dbg, "w", encoding="utf-8") as f:
            json.dump(samples_debug, f, indent=2, ensure_ascii=False)

        print(json.dumps({"metrics": result["metrics"], "out": out_json}, indent=2))
        all_results.append(result)

        # Free GPU memory
        try:
            import torch
            del model
            del tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    summary = []
    for r in all_results:
        summary.append({
            "model": r["model"],
            "n": r["n"],
            "score_mode": r["score_mode"],
            "HL": r["metrics"]["HL"],
            "RL": r["metrics"]["RL"],
            "miF1": r["metrics"]["miF1"],
            "maF1": r["metrics"]["maF1"],
            "AP": r["metrics"]["AP"],
            "runtime_sec": r["runtime_sec"],
            "quant": r["quant"],
            "dtype": r["dtype"]
        })

    summary_path = os.path.join(args.outdir, "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Saved summary: {summary_path}")


if __name__ == "__main__":
    main()