import argparse
import json
from pathlib import Path


DEFAULT_TOLERANCES = {
    "rougeL": {"direction": "drop", "threshold": 0.02},
    "nli_consistency_mean": {"direction": "drop", "threshold": 0.03},
    "perplexity_mean": {"direction": "increase_ratio", "threshold": 1.5},
    "length_mean": {"direction": "abs_ratio", "threshold": 0.5},
    "reward_mean": {"direction": "drop", "threshold": 0.1},
}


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


def _is_regression(name, prev, curr, rule):
    if prev is None or curr is None:
        return False
    try:
        prev_f = float(prev)
        curr_f = float(curr)
    except (TypeError, ValueError):
        return False
    direction = rule["direction"]
    thr = rule["threshold"]
    if direction == "drop":
        return (prev_f - curr_f) > thr
    if direction == "increase":
        return (curr_f - prev_f) > thr
    if direction == "increase_ratio":
        if prev_f <= 0:
            return False
        return (curr_f / prev_f) > thr
    if direction == "abs_ratio":
        if prev_f == 0:
            return curr_f != 0
        return abs(curr_f - prev_f) / abs(prev_f) > thr
    return False


def detect_stage_regression(prev_metrics, curr_metrics, tolerances=None):
    rules = dict(DEFAULT_TOLERANCES)
    if tolerances:
        rules.update(tolerances)

    results = []
    for metric, rule in rules.items():
        prev = _lookup(prev_metrics, metric)
        curr = _lookup(curr_metrics, metric)
        try:
            delta = float(curr) - float(prev) if prev is not None and curr is not None else None
        except (TypeError, ValueError):
            delta = None
        results.append({
            "metric": metric,
            "prev": prev,
            "curr": curr,
            "delta": delta,
            "regressed": _is_regression(metric, prev, curr, rule),
        })
    return results


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _render_markdown(results, prev_path, curr_path):
    lines = []
    lines.append(f"# regression check\n")
    lines.append(f"- prev: `{prev_path}`")
    lines.append(f"- curr: `{curr_path}`\n")
    lines.append("| metric | prev | curr | delta | regressed |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['metric']} | {_fmt(r['prev'])} | {_fmt(r['curr'])} | "
            f"{_fmt(r['delta'])} | {'yes' if r['regressed'] else 'no'} |"
        )
    any_reg = any(r["regressed"] for r in results)
    lines.append("")
    lines.append(f"**overall:** {'REGRESSION DETECTED' if any_reg else 'ok'}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev", required=True)
    ap.add_argument("--curr", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--tolerances_json", default=None)
    args = ap.parse_args()

    with open(args.prev) as f:
        prev = json.load(f)
    with open(args.curr) as f:
        curr = json.load(f)

    tol = None
    if args.tolerances_json:
        with open(args.tolerances_json) as f:
            tol = json.load(f)

    results = detect_stage_regression(prev, curr, tol)
    md = _render_markdown(results, args.prev, args.curr)
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)

    any_reg = any(r["regressed"] for r in results)
    raise SystemExit(1 if any_reg else 0)


if __name__ == "__main__":
    main()
