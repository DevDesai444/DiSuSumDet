from __future__ import annotations

import argparse
import math
import random
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from datasketch import LeanMinHash, MinHash, MinHashLSH
from transformers import AutoModelForCausalLM, AutoTokenizer


TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "politics": [
        "election", "senate", "congress", "president", "government", "minister",
        "parliament", "policy", "vote", "campaign",
    ],
    "business": [
        "market", "stocks", "shares", "revenue", "profit", "earnings", "ceo",
        "company", "merger", "acquisition", "ipo", "economy", "inflation",
    ],
    "tech": [
        "software", "startup", "ai", "chip", "semiconductor", "app", "iphone",
        "android", "google", "microsoft", "apple", "tech", "cyber", "cloud",
    ],
    "sports": [
        "football", "soccer", "basketball", "baseball", "tennis", "olympic",
        "match", "league", "coach", "player", "score", "tournament", "nba",
        "nfl", "mlb",
    ],
    "health": [
        "covid", "virus", "vaccine", "hospital", "doctor", "patient",
        "disease", "cancer", "health", "medical", "drug", "therapy",
    ],
    "science": [
        "research", "scientist", "study", "nasa", "space", "physics",
        "biology", "experiment", "discovery", "climate",
    ],
    "entertainment": [
        "movie", "film", "actor", "actress", "music", "album", "concert",
        "celebrity", "hollywood", "tv", "netflix", "singer",
    ],
    "world": [
        "russia", "ukraine", "china", "india", "iran", "israel", "europe",
        "africa", "war", "united nations", "border", "diplomat",
    ],
    "lifestyle": [
        "recipe", "travel", "fashion", "food", "wedding", "home", "garden",
        "parenting", "diet",
    ],
}

LENGTH_BUCKETS = ("short", "medium", "long")


def _bucket_length(n_tokens: int) -> str:
    if n_tokens < 400:
        return "short"
    if n_tokens < 1000:
        return "medium"
    return "long"


def _classify_topic(text: str) -> str:
    t = text.lower()
    scores: Dict[str, int] = {}
    for cat, kws in TOPIC_KEYWORDS.items():
        s = 0
        for kw in kws:
            if kw in t:
                s += 1
        if s:
            scores[cat] = s
    if not scores:
        return "other"
    return max(scores, key=scores.get)


def _non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    n = sum(1 for c in text if ord(c) > 127)
    return n / len(text)


_CODE_FENCE = re.compile(r"```")
_TABLE_ROW = re.compile(r"^\s*\|.+\|\s*$", re.MULTILINE)


def _content_ok(text: str) -> bool:
    if _non_ascii_ratio(text) > 0.3:
        return False
    if len(_CODE_FENCE.findall(text)) > 3:
        return False
    if len(_TABLE_ROW.findall(text)) > 5:
        return False
    return True


def format_chat_sample(article: str, summary: str, tokenizer) -> dict:
    system_msg = (
        "You are a news summarization assistant. "
        "Generate concise, factually accurate summaries."
    )
    user_msg = f"Summarize the following article:\n\n{article}"

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    # response is just the assistant content followed by the end token; the
    # SFT trainer will concatenate prompt + response and mask the prompt
    # using the response template.
    response = f"{summary}<|im_end|>"
    return {"prompt": prompt, "response": response}


def _shingles(text: str, n: int = 5) -> List[str]:
    toks = text.lower().split()
    if len(toks) < n:
        return [" ".join(toks)] if toks else []
    return [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def _minhash_dedup(
    items: List[dict],
    threshold: float = 0.85,
    num_perm: int = 128,
    ngram: int = 5,
) -> List[dict]:
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept: List[dict] = []
    for idx, ex in enumerate(items):
        m = MinHash(num_perm=num_perm)
        for sh in _shingles(ex["article"], n=ngram):
            m.update(sh.encode("utf-8"))
        lean = LeanMinHash(m)
        key = f"d{idx}"
        if lsh.query(lean):
            continue
        lsh.insert(key, lean)
        kept.append(ex)
    return kept


def _length_filter(
    examples: Iterable[dict],
    tokenizer,
    art_lo: int = 100,
    art_hi: int = 2048,
    sum_lo: int = 20,
    sum_hi: int = 256,
) -> List[dict]:
    out = []
    for ex in examples:
        a_ids = tokenizer(ex["article"], add_special_tokens=False)["input_ids"]
        s_ids = tokenizer(ex["summary"], add_special_tokens=False)["input_ids"]
        if not (art_lo <= len(a_ids) <= art_hi):
            continue
        if not (sum_lo <= len(s_ids) <= sum_hi):
            continue
        ex["article_length"] = len(a_ids)
        ex["summary_length"] = len(s_ids)
        out.append(ex)
    return out


@torch.no_grad()
def _perplexity_filter(
    items: List[dict],
    model_name: str,
    max_ppl: float = 50.0,
    batch_size: int = 8,
    max_len: int = 1024,
) -> List[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    kept: List[dict] = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        texts = [ex["article"] for ex in chunk]
        enc = tok(
            texts,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        ).to(device)

        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        labels = input_ids.clone()
        labels[attn == 0] = -100

        # per-sample loss
        logits = model(input_ids=input_ids, attention_mask=attn).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        flat = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        ).view(shift_labels.size())
        mask = (shift_labels != -100).float()
        per_sample = (flat * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        ppl = per_sample.exp().cpu().tolist()

        for ex, p in zip(chunk, ppl):
            if math.isfinite(p) and p <= max_ppl:
                ex["perplexity"] = float(p)
                kept.append(ex)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return kept


def _stratified_sample(
    items: List[dict], target_size: int, rng: random.Random
) -> List[dict]:
    buckets: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for ex in items:
        key = (ex["topic_category"], _bucket_length(ex["article_length"]))
        buckets[key].append(ex)

    if not buckets:
        return []

    # round-robin draw across non-empty buckets until target reached
    per_bucket_quota = max(1, target_size // max(1, len(buckets)))
    for k in buckets:
        rng.shuffle(buckets[k])

    picked: List[dict] = []
    keys = list(buckets.keys())
    idx_ptr = {k: 0 for k in keys}

    # first pass: take up to quota from each bucket
    for k in keys:
        take = min(per_bucket_quota, len(buckets[k]))
        picked.extend(buckets[k][:take])
        idx_ptr[k] = take

    # top up with round-robin
    while len(picked) < target_size:
        progress = False
        for k in keys:
            if len(picked) >= target_size:
                break
            if idx_ptr[k] < len(buckets[k]):
                picked.append(buckets[k][idx_ptr[k]])
                idx_ptr[k] += 1
                progress = True
        if not progress:
            break

    rng.shuffle(picked)
    return picked[:target_size]


def _load_sources() -> List[dict]:
    out: List[dict] = []

    cnn = load_dataset("cnn_dailymail", "3.0.0", split="train")
    for row in cnn:
        out.append({"article": row["article"], "summary": row["highlights"]})

    xsum = load_dataset("xsum", split="train")
    for row in xsum:
        out.append({"article": row["document"], "summary": row["summary"]})

    return out


def build_sft_dataset(
    output_path: str,
    target_size: int,
    tokenizer_name: str,
    perplexity_model: str,
    seed: int = 42,
) -> Dataset:
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = _load_sources()

    # content filter is cheap, do it first
    raw = [ex for ex in raw if _content_ok(ex["article"])]

    # length filter
    raw = _length_filter(raw, tokenizer)

    # ppl filter (expensive, batched)
    raw = _perplexity_filter(raw, perplexity_model)

    # dedup
    rng.shuffle(raw)
    raw = _minhash_dedup(raw)

    # topic tag
    for ex in raw:
        ex["topic_category"] = _classify_topic(ex["article"])

    # stratified pick
    picked = _stratified_sample(raw, target_size, rng)

    # format
    rows = []
    for ex in picked:
        ch = format_chat_sample(ex["article"], ex["summary"], tokenizer)
        rows.append(
            {
                "prompt": ch["prompt"],
                "response": ch["response"],
                "article_length": ex["article_length"],
                "summary_length": ex["summary_length"],
                "topic_category": ex["topic_category"],
            }
        )

    ds = Dataset.from_list(rows)
    ds.save_to_disk(output_path)
    return ds


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_path", type=str, default="data/sft_dataset")
    p.add_argument("--target_size", type=int, default=50000)
    p.add_argument("--tokenizer_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--perplexity_model", type=str, default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = _parse_args()
    ds = build_sft_dataset(
        output_path=args.output_path,
        target_size=args.target_size,
        tokenizer_name=args.tokenizer_name,
        perplexity_model=args.perplexity_model,
        seed=args.seed,
    )
    print(f"saved {len(ds)} rows to {args.output_path}")


if __name__ == "__main__":
    main()
