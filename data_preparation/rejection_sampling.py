import argparse
import json
import random
from pathlib import Path

from datasets import Dataset, load_from_disk

from data_preparation.preference_pair_generation import (
    _build_prompt,
    _extract_article,
    generate_completions,
)


def rejection_sample_top_bottom(prompts, completions, scores, keep_ratio: float = 0.25):
    """Keep prompts whose best completion lands in the top quartile of best-scores.

    For each kept prompt emit a (chosen, rejected) pair and a gold SFT sample
    using the top1 completion. `scores` is a list of lists matching `completions`.
    """
    per_prompt = []
    for p, comps, scs in zip(prompts, completions, scores):
        cleaned = [(c, s) for c, s in zip(comps, scs) if c and c.strip()]
        if len(cleaned) < 2:
            continue
        cleaned.sort(key=lambda x: x[1], reverse=True)
        per_prompt.append({
            "prompt": p,
            "top_comp": cleaned[0][0],
            "top_score": cleaned[0][1],
            "bot_comp": cleaned[-1][0],
            "bot_score": cleaned[-1][1],
        })

    if not per_prompt:
        return {"pairs": [], "gold": []}

    per_prompt.sort(key=lambda x: x["top_score"], reverse=True)
    cutoff = max(1, int(len(per_prompt) * keep_ratio))
    kept = per_prompt[:cutoff]

    pairs = [{
        "prompt": k["prompt"],
        "chosen": k["top_comp"],
        "rejected": k["bot_comp"],
        "chosen_score": float(k["top_score"]),
        "rejected_score": float(k["bot_score"]),
        "score_gap": float(k["top_score"] - k["bot_score"]),
    } for k in kept]

    gold = [{
        "prompt": k["prompt"],
        "summary": k["top_comp"],
        "score": float(k["top_score"]),
    } for k in kept]

    return {"pairs": pairs, "gold": gold}


def _score_completions(prompts, completions, references, articles, tokenizer, max_summary_tokens=256):
    from data_preparation.quality_scorers import (
        NLIScorer,
        RougeScorer,
        conciseness,
        composite_score,
    )

    nli = NLIScorer()
    rouge = RougeScorer()

    all_scores = []
    for comps, ref, article in zip(completions, references, articles):
        row = []
        for c in comps:
            if not c or not c.strip():
                row.append(0.0)
                continue
            f = nli.entailment(article, c)
            r = rouge.rouge_l_f1(c, ref)
            tok_len = len(tokenizer.encode(c, add_special_tokens=False))
            cs = conciseness(tok_len, max_summary_tokens)
            row.append(composite_score(f, cs, r))
        all_scores.append(row)
    return all_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_dataset_path", default="data/sft_dataset")
    ap.add_argument("--sft_model_path", default="checkpoints/sft")
    ap.add_argument("--output_pairs_path", default="data/preference_pairs_rejection")
    ap.add_argument("--output_gold_path", default="data/rejection_sampled_sft")
    ap.add_argument("--num_prompts", type=int, default=6000)
    ap.add_argument("--completions_per_prompt", type=int, default=8)
    ap.add_argument("--keep_ratio", type=float, default=0.25)
    ap.add_argument("--max_completion_tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=23)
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
    scores = _score_completions(
        prompts, completions, references, articles, tokenizer,
        max_summary_tokens=args.max_completion_tokens,
    )

    res = rejection_sample_top_bottom(prompts, completions, scores, keep_ratio=args.keep_ratio)

    Path(args.output_pairs_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_gold_path).parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(res["pairs"]).save_to_disk(args.output_pairs_path)
    Dataset.from_list(res["gold"]).save_to_disk(args.output_gold_path)

    stats = {
        "num_prompts_sampled": n,
        "num_pairs_kept": len(res["pairs"]),
        "num_gold_kept": len(res["gold"]),
        "keep_ratio": args.keep_ratio,
    }
    with open(args.output_pairs_path + "_stats.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
