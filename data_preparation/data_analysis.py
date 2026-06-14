import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_from_disk


def _pct(values, p):
    if not values:
        return 0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


def _dist(values):
    if not values:
        return {"count": 0, "mean": 0, "median": 0, "p5": 0, "p95": 0, "max": 0, "min": 0}
    return {
        "count": len(values),
        "mean": float(mean(values)),
        "median": float(median(values)),
        "p5": float(_pct(values, 5)),
        "p95": float(_pct(values, 95)),
        "max": float(max(values)),
        "min": float(min(values)),
    }


def _word_len(s):
    if not s:
        return 0
    return len(s.split())


def _length_buckets(values, edges):
    counts = [0] * (len(edges) + 1)
    labels = []
    prev = 0
    for e in edges:
        labels.append(f"{prev}-{e}")
        prev = e
    labels.append(f"{edges[-1]}+")
    for v in values:
        placed = False
        for i, e in enumerate(edges):
            if v <= e:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return dict(zip(labels, counts))


def _load_sibling_stats(dataset_path):
    p = Path(dataset_path).parent / (Path(dataset_path).name + "_stats.json")
    if p.exists():
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _histogram_png(values, path, title, xlabel):
    if not values:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=50, color="#444444", edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def analyze_sft(ds):
    article_field = "article" if "article" in ds.column_names else None
    summary_field = "summary" if "summary" in ds.column_names else (
        "highlights" if "highlights" in ds.column_names else None
    )

    articles = ds[article_field] if article_field else []
    summaries = ds[summary_field] if summary_field else []

    a_lens = [_word_len(x) for x in articles]
    s_lens = [_word_len(x) for x in summaries]

    topic_counts = {}
    if "topic" in ds.column_names:
        topic_counts = dict(Counter(ds["topic"]))
    elif "source" in ds.column_names:
        topic_counts = dict(Counter(ds["source"]))

    sft_edges = [64, 128, 256, 512, 1024, 2048]
    sum_edges = [16, 32, 64, 128, 256]

    return {
        "n_rows": len(ds),
        "article_length": _dist(a_lens),
        "summary_length": _dist(s_lens),
        "article_length_buckets": _length_buckets(a_lens, sft_edges),
        "summary_length_buckets": _length_buckets(s_lens, sum_edges),
        "topic_counts": topic_counts,
        "_article_lens": a_lens,
        "_summary_lens": s_lens,
    }


def analyze_preference(ds, sibling_stats):
    score_gaps = []
    if "score_gap" in ds.column_names:
        score_gaps = [float(x) for x in ds["score_gap"]]
    elif "chosen_score" in ds.column_names and "rejected_score" in ds.column_names:
        cs = ds["chosen_score"]
        rs = ds["rejected_score"]
        score_gaps = [float(c) - float(r) for c, r in zip(cs, rs)]

    chosen_lens = [_word_len(x) for x in ds["chosen"]] if "chosen" in ds.column_names else []
    rejected_lens = [_word_len(x) for x in ds["rejected"]] if "rejected" in ds.column_names else []

    retention = sibling_stats.get("retention_rate")
    if retention is None and "raw_count" in sibling_stats and "kept_count" in sibling_stats:
        raw = sibling_stats["raw_count"]
        kept = sibling_stats["kept_count"]
        retention = (kept / raw) if raw else None

    return {
        "n_rows": len(ds),
        "score_gap": _dist(score_gaps),
        "chosen_length": _dist(chosen_lens),
        "rejected_length": _dist(rejected_lens),
        "length_delta_mean": (mean([c - r for c, r in zip(chosen_lens, rejected_lens)])
                              if chosen_lens and rejected_lens else 0),
        "retention_rate": retention,
        "sibling_stats": sibling_stats,
    }


def analyze_ppo_prompts(ds):
    prompts = ds["prompt"] if "prompt" in ds.column_names else []
    p_lens = [_word_len(x) for x in prompts]
    topic_counts = {}
    if "topic" in ds.column_names:
        topic_counts = dict(Counter(ds["topic"]))
    elif "source" in ds.column_names:
        topic_counts = dict(Counter(ds["source"]))
    return {
        "n_rows": len(ds),
        "prompt_length": _dist(p_lens),
        "topic_counts": topic_counts,
    }


def _fmt_dist(name, d):
    return (
        f"### {name}\n"
        f"- count: {d['count']}\n"
        f"- mean: {d['mean']:.1f}\n"
        f"- median: {d['median']:.1f}\n"
        f"- p5: {d['p5']:.1f}\n"
        f"- p95: {d['p95']:.1f}\n"
        f"- min: {d['min']:.1f}\n"
        f"- max: {d['max']:.1f}\n"
    )


def _fmt_counts(name, counts):
    lines = [f"### {name}"]
    if not counts:
        lines.append("- (none)")
        return "\n".join(lines) + "\n"
    for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        lines.append(f"- {k}: {v}")
    return "\n".join(lines) + "\n"


def render_markdown(kind, dataset_path, stats):
    lines = [f"# data stats: {kind}", f"- path: `{dataset_path}`", f"- rows: {stats['n_rows']}", ""]
    if kind == "sft":
        lines.append(_fmt_dist("article length (words)", stats["article_length"]))
        lines.append(_fmt_dist("summary length (words)", stats["summary_length"]))
        lines.append(_fmt_counts("article length buckets", stats["article_length_buckets"]))
        lines.append(_fmt_counts("summary length buckets", stats["summary_length_buckets"]))
        lines.append(_fmt_counts("topic counts", stats["topic_counts"]))
    elif kind == "preference":
        lines.append(_fmt_dist("score gap (chosen - rejected)", stats["score_gap"]))
        lines.append(_fmt_dist("chosen length (words)", stats["chosen_length"]))
        lines.append(_fmt_dist("rejected length (words)", stats["rejected_length"]))
        lines.append(f"- mean length delta (chosen - rejected): {stats['length_delta_mean']:.2f}")
        ret = stats["retention_rate"]
        lines.append(f"- retention rate: {ret:.4f}" if ret is not None else "- retention rate: n/a")
    elif kind == "ppo_prompts":
        lines.append(_fmt_dist("prompt length (words)", stats["prompt_length"]))
        lines.append(_fmt_counts("topic counts", stats["topic_counts"]))
    return "\n".join(lines)


def _strip_private(stats):
    return {k: v for k, v in stats.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--kind", required=True, choices=["sft", "preference", "ppo_prompts"])
    ap.add_argument("--output_md", default="results/data_stats.md")
    ap.add_argument("--output_json", default="results/data_stats.json")
    ap.add_argument("--hist_path", default="results/sft_length_hist.png")
    args = ap.parse_args()

    ds = load_from_disk(args.dataset_path)
    # handle DatasetDict
    if hasattr(ds, "column_names") and isinstance(ds.column_names, dict):
        split = "train" if "train" in ds else list(ds.keys())[0]
        ds = ds[split]

    if args.kind == "sft":
        stats = analyze_sft(ds)
        _histogram_png(stats["_article_lens"],
                       args.hist_path,
                       "sft article length (words)",
                       "words")
        sum_hist = args.hist_path.replace(".png", "_summary.png")
        _histogram_png(stats["_summary_lens"], sum_hist,
                       "sft summary length (words)", "words")
    elif args.kind == "preference":
        stats = analyze_preference(ds, _load_sibling_stats(args.dataset_path))
    else:
        stats = analyze_ppo_prompts(ds)

    md = render_markdown(args.kind, args.dataset_path, stats)
    os.makedirs(os.path.dirname(args.output_md) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)

    with open(args.output_md, "w") as f:
        f.write(md)
    with open(args.output_json, "w") as f:
        json.dump(_strip_private(stats), f, indent=2, default=str)

    print(md)


if __name__ == "__main__":
    main()
