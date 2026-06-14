import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

PPL_REF_MODEL = "Qwen/Qwen2.5-0.5B"


def _hf_generate(checkpoint_path, tokenizer, prompts, max_new_tokens, sampling, seed):
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    out_ids = []
    out_texts = []
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt").to(model.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=bool(sampling),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        if sampling:
            gen_kwargs.update(
                temperature=sampling.get("temperature", 0.7),
                top_p=sampling.get("top_p", 0.9),
            )
            torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new_ids = out[0, enc["input_ids"].shape[1]:].tolist()
        out_ids.append(new_ids)
        out_texts.append(tokenizer.decode(new_ids, skip_special_tokens=True))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_ids, out_texts


def _vllm_generate(checkpoint_path, prompts, max_new_tokens, sampling, seed):
    # vllm import is local so the module is importable without it installed
    from vllm import LLM, SamplingParams

    llm = LLM(model=checkpoint_path, dtype="bfloat16", seed=seed)
    if sampling:
        sp = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=sampling.get("temperature", 0.7),
            top_p=sampling.get("top_p", 0.9),
            seed=seed,
        )
    else:
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=0.0)

    outputs = llm.generate(prompts, sp)
    out_ids = []
    out_texts = []
    for o in outputs:
        out_ids.append(list(o.outputs[0].token_ids))
        out_texts.append(o.outputs[0].text)

    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_ids, out_texts


def _token_match(a_ids, b_ids):
    # fraction of matching tokens position-wise, up to min length
    rates = []
    first_div = []
    for a, b in zip(a_ids, b_ids):
        n = min(len(a), len(b))
        if n == 0:
            rates.append(0.0)
            first_div.append(0)
            continue
        matches = sum(1 for i in range(n) if a[i] == b[i])
        rates.append(matches / n)
        div = -1
        for i in range(n):
            if a[i] != b[i]:
                div = i
                break
        if div == -1 and len(a) != len(b):
            div = n
        first_div.append(div)
    mean_rate = sum(rates) / len(rates) if rates else 0.0
    # mean first_divergence_position excluding fully-matching prompts (-1)
    divs = [d for d in first_div if d != -1]
    mean_div = sum(divs) / len(divs) if divs else -1
    return mean_rate, mean_div


def _rouge_pool(texts_a, texts_b):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for a, b in zip(texts_a, texts_b):
        if not a.strip() or not b.strip():
            scores.append(0.0)
            continue
        s = scorer.score(a, b)["rougeL"].fmeasure
        scores.append(s)
    return sum(scores) / len(scores) if scores else 0.0


def _perplexity(texts, ref_model_name=PPL_REF_MODEL):
    tok = AutoTokenizer.from_pretrained(ref_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        ref_model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    ppls = []
    for t in texts:
        if not t.strip():
            continue
        enc = tok(t, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model(**enc, labels=enc["input_ids"])
        ppls.append(float(torch.exp(out.loss).item()))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return sum(ppls) / len(ppls) if ppls else float("nan")


def _tokenizer_sanity(checkpoint_path, prompts):
    # Encode each prompt with the same tokenizer twice through different code
    # paths and confirm ids match. vLLM uses the same HF tokenizer under the
    # hood but version skew has caused id mismatches before.
    tok = AutoTokenizer.from_pretrained(checkpoint_path)
    mismatches = 0
    examples = []
    try:
        from vllm.transformers_utils.tokenizer import get_tokenizer
        vtok = get_tokenizer(checkpoint_path)
    except Exception:
        return {"checked": False, "mismatches": 0, "examples": []}

    for p in prompts:
        a = tok(p, add_special_tokens=False)["input_ids"]
        b = vtok(p, add_special_tokens=False)["input_ids"]
        if a != b:
            mismatches += 1
            if len(examples) < 3:
                examples.append({"prompt_head": p[:80], "hf_len": len(a), "vllm_len": len(b)})
    return {"checked": True, "mismatches": mismatches, "examples": examples}


def _write_md_table(metrics, out_path):
    md_path = Path(out_path).with_suffix(".md")
    lines = [
        "| metric | value |",
        "| --- | --- |",
    ]
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    md_path.write_text("\n".join(lines) + "\n")


def compare_pytorch_vllm(
    checkpoint_path: str,
    prompts: list,
    max_new_tokens: int = 256,
    sampling: dict | None = None,
    seed: int = 0,
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    tok_check = _tokenizer_sanity(checkpoint_path, prompts)

    # PyTorch path first so vLLM doesn't hold GPU memory
    hf_ids, hf_texts = _hf_generate(
        checkpoint_path, tokenizer, prompts, max_new_tokens, sampling, seed
    )
    vllm_ids, vllm_texts = _vllm_generate(
        checkpoint_path, prompts, max_new_tokens, sampling, seed
    )

    match_rate, mean_first_div = _token_match(hf_ids, vllm_ids)

    metrics = {
        "n_prompts": len(prompts),
        "sampling": "greedy" if not sampling else "stochastic",
        "greedy_token_match_rate": match_rate,
        "first_divergence_position": mean_first_div,
        "tokenizer_check_run": tok_check["checked"],
        "tokenizer_mismatches": tok_check["mismatches"],
    }

    if sampling:
        metrics["distribution_rouge"] = _rouge_pool(hf_texts, vllm_texts)
        hf_ppl = _perplexity(hf_texts)
        vllm_ppl = _perplexity(vllm_texts)
        metrics["pytorch_perplexity"] = hf_ppl
        metrics["vllm_perplexity"] = vllm_ppl
        metrics["perplexity_delta"] = vllm_ppl - hf_ppl

    if tok_check["examples"]:
        metrics["tokenizer_mismatch_examples"] = tok_check["examples"]

    return metrics


def _load_prompts(path, n):
    ds = load_from_disk(path)
    # eval_holdout has article+summary pairs; build the chat prompt
    sys_msg = "You are a news summarization assistant. Generate concise, factually accurate summaries."
    prompts = []
    for row in ds.select(range(min(n, len(ds)))):
        article = row.get("article") or row.get("document") or ""
        p = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\nSummarize the following article:\n\n{article}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        prompts.append(p)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--eval_prompts_path", default="data/eval_holdout")
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--num_prompts", type=int, default=50)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--sampling", action="store_true",
                    help="use temperature/top_p sampling instead of greedy")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prompts = _load_prompts(args.eval_prompts_path, args.num_prompts)
    sampling = None
    if args.sampling:
        sampling = {"temperature": args.temperature, "top_p": args.top_p}

    metrics = compare_pytorch_vllm(
        args.checkpoint_path, prompts,
        max_new_tokens=args.max_new_tokens,
        sampling=sampling,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    _write_md_table(metrics, args.output_path)


if __name__ == "__main__":
    main()
