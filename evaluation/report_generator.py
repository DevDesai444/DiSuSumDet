import argparse
import json
from pathlib import Path


METRIC_ORDER = [
    "rouge1",
    "rouge2",
    "rougeL",
    "nli_consistency_mean",
    "nli_entailment_mean",
    "perplexity_mean",
    "length_mean",
    "length_std",
    "reward_mean",
    "reward_std",
    "winrate_vs_base",
]


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, prefix=key + "."))
        else:
            out[key] = v
    return out


def _lookup(metrics, name):
    if name in metrics:
        return metrics[name]
    flat = _flatten(metrics)
    if name in flat:
        return flat[name]
    for k, v in flat.items():
        if k.endswith("." + name):
            return v
    return None


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def write_regression_table(stage_metrics, output_md_path):
    # stage_metrics: list of {"label": str, "metrics": dict}
    labels = [s["label"] for s in stage_metrics]
    metrics_dicts = [s["metrics"] for s in stage_metrics]

    # union of metrics seen across stages, preserving canonical order then extras
    seen = set()
    rows = []
    for m in METRIC_ORDER:
        for md in metrics_dicts:
            if _lookup(md, m) is not None:
                rows.append(m)
                seen.add(m)
                break

    extras = set()
    for md in metrics_dicts:
        for k in _flatten(md).keys():
            short = k.split(".")[-1]
            if short not in seen and short not in extras:
                extras.add(short)
                rows.append(short)

    lines = []
    lines.append("# evaluation table\n")
    header = "| metric | " + " | ".join(labels) + " |"
    sep = "|---|" + "|".join(["---"] * len(labels)) + "|"
    lines.append(header)
    lines.append(sep)
    for metric in rows:
        cells = [_fmt(_lookup(md, metric)) for md in metrics_dicts]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")

    out = Path(output_md_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--output_md", required=True)
    args = ap.parse_args()

    if len(args.inputs) != len(args.labels):
        raise SystemExit("inputs and labels must have the same length")

    stages = []
    for label, path in zip(args.labels, args.inputs):
        with open(path) as f:
            stages.append({"label": label, "metrics": json.load(f)})

    write_regression_table(stages, args.output_md)


if __name__ == "__main__":
    main()
