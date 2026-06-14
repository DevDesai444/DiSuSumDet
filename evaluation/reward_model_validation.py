import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@torch.no_grad()
def _score(rm_model, tokenizer, texts, device, max_length=2048, batch_size=8):
    scores = []
    rm_model.eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        out = rm_model(**enc)
        logits = out.logits
        if logits.dim() == 2 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        elif logits.dim() == 2 and logits.shape[-1] > 1:
            logits = logits[:, 0]
        scores.extend(logits.float().cpu().tolist())
    return scores


def _pair_texts(pairs):
    chosen, rejected = [], []
    for ex in pairs:
        prompt = ex["prompt"]
        chosen.append(prompt + ex["chosen"])
        rejected.append(prompt + ex["rejected"])
    return chosen, rejected


def preference_accuracy(rm_model, tokenizer, pairs) -> float:
    """Fraction of pairs where r(chosen) > r(rejected). Design target: 73%."""
    device = next(rm_model.parameters()).device
    chosen_texts, rejected_texts = _pair_texts(pairs)
    rc = _score(rm_model, tokenizer, chosen_texts, device)
    rr = _score(rm_model, tokenizer, rejected_texts, device)
    wins = sum(1 for a, b in zip(rc, rr) if a > b)
    return wins / max(len(pairs), 1)


def margin_histogram(rm_model, tokenizer, pairs, num_bins=20) -> dict:
    device = next(rm_model.parameters()).device
    chosen_texts, rejected_texts = _pair_texts(pairs)
    rc = np.array(_score(rm_model, tokenizer, chosen_texts, device))
    rr = np.array(_score(rm_model, tokenizer, rejected_texts, device))
    margins = rc - rr
    counts, edges = np.histogram(margins, bins=num_bins)
    return {
        "bin_edges": edges.tolist(),
        "counts": counts.tolist(),
        "mean_margin": float(margins.mean()),
        "std_margin": float(margins.std()),
    }


def calibration_curve(rm_model, tokenizer, pairs, num_bins=10) -> dict:
    device = next(rm_model.parameters()).device
    chosen_texts, rejected_texts = _pair_texts(pairs)
    rc = np.array(_score(rm_model, tokenizer, chosen_texts, device))
    rr = np.array(_score(rm_model, tokenizer, rejected_texts, device))

    # predicted reward = max of the two; actual win = composite of higher-reward
    # item is also the higher composite score
    chosen_comp = np.array([ex.get("chosen_score", 1.0) for ex in pairs])
    rejected_comp = np.array([ex.get("rejected_score", 0.0) for ex in pairs])

    pred_higher = np.where(rc >= rr, rc, rr)
    pred_lower = np.where(rc >= rr, rr, rc)
    margins = pred_higher - pred_lower

    rm_chose_chosen = rc >= rr
    composite_chose_chosen = chosen_comp >= rejected_comp
    correct = (rm_chose_chosen == composite_chose_chosen).astype(np.float32)

    # bin by margin
    edges = np.quantile(margins, np.linspace(0, 1, num_bins + 1))
    edges[-1] += 1e-6
    bin_ids = np.digitize(margins, edges) - 1
    bin_ids = np.clip(bin_ids, 0, num_bins - 1)

    bin_centers, bin_acc, bin_counts = [], [], []
    for b in range(num_bins):
        mask = bin_ids == b
        n = int(mask.sum())
        if n == 0:
            continue
        bin_centers.append(float(margins[mask].mean()))
        bin_acc.append(float(correct[mask].mean()))
        bin_counts.append(n)

    return {
        "bin_centers": bin_centers,
        "bin_accuracy": bin_acc,
        "bin_counts": bin_counts,
        "num_bins": num_bins,
    }


def spearman_correlation(rm_model, tokenizer, prompts, completions, composite_scores) -> float:
    device = next(rm_model.parameters()).device
    texts = [p + c for p, c in zip(prompts, completions)]
    rm_scores = _score(rm_model, tokenizer, texts, device)
    if len(set(rm_scores)) < 2 or len(set(composite_scores)) < 2:
        return 0.0
    rho, _ = spearmanr(rm_scores, composite_scores)
    return float(rho) if rho == rho else 0.0  # NaN guard


def _plot_calibration(cal, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    if cal["bin_centers"]:
        ax.plot(cal["bin_centers"], cal["bin_accuracy"], marker="o")
    ax.axhline(0.5, linestyle="--", linewidth=0.8)
    ax.set_xlabel("Reward margin")
    ax.set_ylabel("Agreement with composite score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Reward model calibration")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward_model_path", type=str, default="checkpoints/reward_model")
    ap.add_argument("--preference_dataset_path", type=str, default="data/preference_pairs")
    ap.add_argument("--output_path", type=str, default="results/rm_validation.json")
    ap.add_argument("--num_pairs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.reward_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rm_model = AutoModelForSequenceClassification.from_pretrained(
        args.reward_model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        num_labels=1,
    ).to(device)
    rm_model.config.pad_token_id = tokenizer.pad_token_id

    ds = load_from_disk(args.preference_dataset_path)
    if hasattr(ds, "keys") and "test" in ds:
        ds = ds["test"]
    elif hasattr(ds, "keys") and "validation" in ds:
        ds = ds["validation"]
    elif hasattr(ds, "keys"):
        ds = ds[list(ds.keys())[0]]

    n = min(args.num_pairs, len(ds))
    ds = ds.shuffle(seed=args.seed).select(range(n))
    pairs = [ds[i] for i in range(n)]

    acc = preference_accuracy(rm_model, tokenizer, pairs)
    hist = margin_histogram(rm_model, tokenizer, pairs)
    cal = calibration_curve(rm_model, tokenizer, pairs)

    prompts = [ex["prompt"] for ex in pairs]
    completions, composites = [], []
    for ex in pairs:
        # use the chosen side; fall back to rejected if missing scores
        if "chosen_score" in ex:
            completions.append(ex["chosen"])
            composites.append(float(ex["chosen_score"]))
        else:
            completions.append(ex["chosen"])
            composites.append(1.0)
        prompts.append(ex["prompt"])
        completions.append(ex["rejected"])
        composites.append(float(ex.get("rejected_score", 0.0)))
    # prompts was doubled above; rebuild cleanly
    prompts = []
    completions = []
    composites = []
    for ex in pairs:
        prompts.append(ex["prompt"])
        completions.append(ex["chosen"])
        composites.append(float(ex.get("chosen_score", 1.0)))
        prompts.append(ex["prompt"])
        completions.append(ex["rejected"])
        composites.append(float(ex.get("rejected_score", 0.0)))

    rho = spearman_correlation(rm_model, tokenizer, prompts, completions, composites)

    out_dir = Path(args.output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "rm_calibration.png"
    _plot_calibration(cal, plot_path)

    payload = {
        "preference_accuracy": acc,
        "spearman_rho": rho,
        "margin_histogram": hist,
        "calibration": cal,
        "num_pairs": n,
        "calibration_plot": str(plot_path),
    }
    with open(args.output_path, "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
