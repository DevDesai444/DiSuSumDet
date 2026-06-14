import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from evaluation.automatic_metrics import (
    compute_nli_consistency,
    compute_perplexity,
    compute_reward,
    compute_rouge,
    length_stats,
)
from evaluation.llm_judge import pairwise_winrate
from evaluation.training_serving_consistency import compare_pytorch_vllm
from serving.vllm_inference import VLLMGenerator


SYSTEM_PROMPT = (
    "You are a news summarization assistant. "
    "Generate concise, factually accurate summaries."
)


def build_prompt(article):
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nSummarize the following article:\n\n{article}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--eval_dataset_path", type=str, default="data/eval_holdout")
    p.add_argument("--output_path", type=str, required=True)
    p.add_argument("--stage_name", type=str, required=True)
    p.add_argument("--reward_model_path", type=str, default="checkpoints/reward_model")
    p.add_argument("--base_model_path", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--reference_outputs_path", type=str, default=None)
    p.add_argument("--num_judge_samples", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _write_markdown_summary(md_path, stage, metrics):
    rouge = metrics["rouge"]
    nli = metrics["nli"]
    ppl = metrics["perplexity"]
    lens = metrics["length"]
    rwd = metrics["reward"]
    consistency = metrics.get("serving_consistency", {})
    winrate = metrics.get("winrate")

    lines = []
    lines.append(f"# Eval summary - {stage}")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    lines.append(f"| rouge1 | {rouge['rouge1']:.4f} |")
    lines.append(f"| rouge2 | {rouge['rouge2']:.4f} |")
    lines.append(f"| rougeL | {rouge['rougeL']:.4f} |")
    lines.append(f"| nli mean entailment | {nli['mean_entailment']:.4f} |")
    lines.append(f"| nli frac >= 0.5 | {nli['frac_ge_0.5']:.4f} |")
    lines.append(f"| nli frac >= 0.75 | {nli['frac_ge_0.75']:.4f} |")
    lines.append(f"| length mean | {lens['mean']:.1f} |")
    lines.append(f"| length p95 | {lens['p95']:.1f} |")
    lines.append(f"| perplexity mean | {ppl['mean']:.3f} |")
    lines.append(f"| perplexity p95 | {ppl['p95']:.3f} |")
    lines.append(f"| reward mean | {rwd['mean']:.4f} |")
    lines.append(f"| reward std | {rwd['std']:.4f} |")
    if consistency:
        lines.append(f"| pytorch/vllm agreement | {consistency.get('agreement_rate', 0.0):.4f} |")
    if winrate is not None:
        lines.append(f"| win-rate vs reference | {winrate.get('win_rate', 0.0):.4f} |")
    lines.append("")
    Path(md_path).write_text("\n".join(lines))


def main():
    args = parse_args()
    random.seed(args.seed)

    ds = load_from_disk(args.eval_dataset_path)
    articles = list(ds["article"])
    references = list(ds["summary"])
    prompts = [build_prompt(a) for a in articles]

    gen = VLLMGenerator(args.checkpoint_path)

    greedy = gen.generate(
        prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        top_p=1.0,
    )

    sampled = gen.generate(
        prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=0.7,
        top_p=0.9,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)

    rouge = compute_rouge(greedy, references)
    nli = compute_nli_consistency(articles, greedy)
    ppl = compute_perplexity(greedy)
    lens = length_stats(greedy, tokenizer)
    rwd = compute_reward(prompts, greedy, args.reward_model_path)

    # serving consistency on a small slice
    idx = random.sample(range(len(prompts)), k=min(50, len(prompts)))
    consistency = compare_pytorch_vllm(
        model_path=args.checkpoint_path,
        prompts=[prompts[i] for i in idx],
        max_new_tokens=args.max_new_tokens,
    )

    winrate = None
    if args.reference_outputs_path and os.path.exists(args.reference_outputs_path):
        with open(args.reference_outputs_path) as f:
            ref_data = json.load(f)
        ref_completions = ref_data.get("sampled_completions") or ref_data.get("completions")
        if ref_completions and len(ref_completions) == len(sampled):
            k = min(args.num_judge_samples, len(sampled))
            jidx = random.sample(range(len(sampled)), k=k)
            winrate = pairwise_winrate(
                prompts=[prompts[i] for i in jidx],
                candidates_a=[sampled[i] for i in jidx],
                candidates_b=[ref_completions[i] for i in jidx],
            )

    out = {
        "stage": args.stage_name,
        "checkpoint": args.checkpoint_path,
        "n_eval": len(prompts),
        "rouge": rouge,
        "nli": nli,
        "perplexity": ppl,
        "length": lens,
        "reward": rwd,
        "serving_consistency": consistency,
        "winrate": winrate,
        "greedy_completions": greedy,
        "sampled_completions": sampled,
    }

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(out, f, indent=2)

    md_path = os.path.splitext(args.output_path)[0] + ".md"
    _write_markdown_summary(md_path, args.stage_name, out)


if __name__ == "__main__":
    main()
