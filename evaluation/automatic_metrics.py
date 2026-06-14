import math
from statistics import median

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from data_preparation.quality_scorers import NLIScorer, RougeScorer


def _percentile(values, p):
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, p))


def compute_rouge(predictions, references):
    scorer = RougeScorer()
    r1, r2, rl = [], [], []
    for pred, ref in zip(predictions, references):
        s = scorer.score(pred, ref)
        r1.append(s["rouge1"])
        r2.append(s["rouge2"])
        rl.append(s["rougeL"])
    n = max(len(r1), 1)
    return {
        "rouge1": sum(r1) / n,
        "rouge2": sum(r2) / n,
        "rougeL": sum(rl) / n,
    }


def compute_nli_consistency(articles, summaries, scorer: NLIScorer = None):
    if scorer is None:
        scorer = NLIScorer()
    scores = scorer.batch_score(articles, summaries)
    scores = [float(s) for s in scores]
    if not scores:
        return {"mean_entailment": 0.0, "frac_ge_0.5": 0.0, "frac_ge_0.75": 0.0}
    mean_e = sum(scores) / len(scores)
    f50 = sum(1 for s in scores if s >= 0.5) / len(scores)
    f75 = sum(1 for s in scores if s >= 0.75) / len(scores)
    return {
        "mean_entailment": mean_e,
        "frac_ge_0.5": f50,
        "frac_ge_0.75": f75,
    }


def compute_perplexity(predictions, model_name="Qwen/Qwen2.5-0.5B", batch_size=8, max_length=512):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    ppls = []
    with torch.no_grad():
        for i in range(0, len(predictions), batch_size):
            batch = predictions[i : i + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            input_ids = enc["input_ids"]
            attn = enc["attention_mask"]
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            # shift for next-token loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()
            shift_mask = attn[..., 1:].contiguous()
            loss = cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.size())
            loss = loss * shift_mask
            tok_counts = shift_mask.sum(dim=1).clamp(min=1)
            nll = loss.sum(dim=1) / tok_counts
            for x in nll.float().cpu().tolist():
                ppls.append(math.exp(min(x, 20.0)))

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    if not ppls:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "mean": sum(ppls) / len(ppls),
        "median": float(median(ppls)),
        "p95": _percentile(ppls, 95),
    }


def length_stats(summaries, tokenizer):
    lens = []
    for s in summaries:
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        lens.append(len(ids))
    if not lens:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "mean": sum(lens) / len(lens),
        "median": float(median(lens)),
        "p95": _percentile(lens, 95),
    }


def _load_reward_model(reward_model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(reward_model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        reward_model_path,
        num_labels=1,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    return tok, model, device


def compute_reward(prompts, completions, reward_model_path):
    tok, model, device = _load_reward_model(reward_model_path)
    rewards = []
    with torch.no_grad():
        for prompt, completion in zip(prompts, completions):
            text = prompt + completion
            enc = tok(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(device)
            out = model(**enc).logits.squeeze(-1).float().cpu().item()
            rewards.append(out)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    if not rewards:
        return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p90": 0.0}
    arr = np.asarray(rewards, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p10": _percentile(rewards, 10),
        "p90": _percentile(rewards, 90),
    }
