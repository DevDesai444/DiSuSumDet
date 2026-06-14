import argparse
import json
import os
import random
import re
from pathlib import Path

from datasets import Dataset, load_from_disk


SYSTEM_MSG = "You are a news summarization assistant. Generate concise, factually accurate summaries."


def _build_prompt(article: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_MSG}<|im_end|>\n"
        f"<|im_start|>user\nSummarize the following article:\n\n{article}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


_ARTICLE_RE = re.compile(
    r"Summarize the following article:\s*\n\s*(.*?)<\|im_end\|>",
    re.DOTALL,
)


def _extract_article(prompt: str) -> str:
    m = _ARTICLE_RE.search(prompt)
    if not m:
        # fallback: assume the prompt is already the raw article
        return prompt.strip()
    return m.group(1).strip()


def generate_completions(
    prompts,
    model_path: str,
    num_per_prompt: int = 8,
    temperatures=(0.3, 0.5, 0.7, 0.9, 1.0, 0.7, 0.5, 0.7),
    max_new_tokens: int = 256,
    top_p: float = 0.95,
):
    from vllm import LLM, SamplingParams

    if len(temperatures) < num_per_prompt:
        # pad by cycling
        reps = (num_per_prompt + len(temperatures) - 1) // len(temperatures)
        temperatures = (list(temperatures) * reps)[:num_per_prompt]
    else:
        temperatures = list(temperatures)[:num_per_prompt]

    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=True)

    out = [[] for _ in prompts]
    for i, temp in enumerate(temperatures):
        sp = SamplingParams(
            temperature=temp,
            top_p=top_p,
            max_tokens=max_new_tokens,
            n=1,
            seed=1000 + i,
        )
        results = llm.generate(prompts, sp)
        # vllm preserves request order
        for j, r in enumerate(results):
            out[j].append(r.outputs[0].text.strip())
    return out


def build_preference_pairs(
    prompts,
    completions,
    references,
    articles,
    tokenizer,
    score_gap_threshold: float = 0.05,
    max_summary_tokens: int = 256,
    target_pairs: int = 45000,
):
    from data_preparation.quality_scorers import (
        NLIScorer,
        RougeScorer,
        conciseness,
        composite_score,
    )

    nli = NLIScorer()
    rouge = RougeScorer()

    pairs = []
    for prompt, comps, ref, article in zip(prompts, completions, references, articles):
        scored = []
        for c in comps:
            if not c or not c.strip():
                continue
            f = nli.entailment(article, c)
            r = rouge.rouge_l_f1(c, ref)
            tok_len = len(tokenizer.encode(c, add_special_tokens=False))
            cs = conciseness(tok_len, max_summary_tokens)
            s = composite_score(f, cs, r)
            scored.append((c, s))

        if len(scored) < 2:
            continue

        scored.sort(key=lambda x: x[1], reverse=True)
        chosen, chosen_score = scored[0]
        rejected, rejected_score = scored[-1]
        gap = chosen_score - rejected_score
        if gap < score_gap_threshold:
            continue

        pairs.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "chosen_score": float(chosen_score),
            "rejected_score": float(rejected_score),
            "score_gap": float(gap),
        })

    if len(pairs) > target_pairs:
        pairs.sort(key=lambda x: x["score_gap"], reverse=True)
        pairs = pairs[:target_pairs]

    return pairs


def _percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_dataset_path", default="data/sft_dataset")
    ap.add_argument("--sft_model_path", default="checkpoints/sft")
    ap.add_argument("--output_path", default="data/preference_pairs")
    ap.add_argument("--num_prompts", type=int, default=15000)
    ap.add_argument("--completions_per_prompt", type=int, default=8)
    ap.add_argument("--target_pairs", type=int, default=45000)
    ap.add_argument("--score_gap_threshold", type=float, default=0.05)
    ap.add_argument("--max_completion_tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    ds = load_from_disk(args.sft_dataset_path)
    n = min(args.num_prompts, len(ds))
    rng = random.Random(args.seed)
    idxs = rng.sample(range(len(ds)), n)
    rows = [ds[i] for i in idxs]

    articles = []
    references = []
    prompts = []
    for row in rows:
        # SFT pipeline stores at least the article and target summary
        article = row.get("article") or row.get("document") or _extract_article(row.get("prompt", ""))
        ref = row.get("summary") or row.get("highlights") or row.get("target", "")
        articles.append(article)
        references.append(ref)
        prompts.append(_build_prompt(article))

    completions = generate_completions(
        prompts,
        args.sft_model_path,
        num_per_prompt=args.completions_per_prompt,
        max_new_tokens=args.max_completion_tokens,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_path)

    pairs = build_preference_pairs(
        prompts=prompts,
        completions=completions,
        references=references,
        articles=articles,
        tokenizer=tokenizer,
        score_gap_threshold=args.score_gap_threshold,
        max_summary_tokens=args.max_completion_tokens,
        target_pairs=args.target_pairs,
    )

    out_ds = Dataset.from_list(pairs)
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    out_ds.save_to_disk(args.output_path)

    gaps = [p["score_gap"] for p in pairs]
    stats = {
        "num_prompts_sampled": n,
        "num_pairs_kept": len(pairs),
        "retention_rate": len(pairs) / max(n, 1),
        "gap_mean": float(sum(gaps) / len(gaps)) if gaps else 0.0,
        "gap_median": float(_percentile(gaps, 0.5)),
        "gap_p10": float(_percentile(gaps, 0.1)),
        "gap_p90": float(_percentile(gaps, 0.9)),
        "score_gap_threshold": args.score_gap_threshold,
    }
    with open(args.output_path + "_stats.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
