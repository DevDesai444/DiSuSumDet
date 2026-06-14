import argparse
import json
import os
from typing import Optional

from datasets import load_from_disk


SYSTEM_PROMPT = (
    "You are a news summarization assistant. "
    "Generate concise, factually accurate summaries."
)


def _build_chat_prompt(article: str) -> str:
    # Qwen chat template, kept explicit so vLLM doesn't have to apply it.
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        "Summarize the following article:\n\n"
        f"{article}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class VLLMGenerator:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 2048,
        dtype: str = "bfloat16",
    ):
        from vllm import LLM

        self.model_path = model_path
        self.max_model_len = max_model_len
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            trust_remote_code=True,
        )

    def generate(
        self,
        prompts: list[str],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 256,
        seed: Optional[int] = None,
        return_logprobs: bool = False,
    ) -> list[dict]:
        from vllm import SamplingParams

        sp_kwargs = dict(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )
        if seed is not None:
            sp_kwargs["seed"] = seed
        if return_logprobs:
            sp_kwargs["logprobs"] = 1

        sampling = SamplingParams(**sp_kwargs)
        outs = self.llm.generate(prompts, sampling)

        results = []
        for o in outs:
            comp = o.outputs[0]
            lp = None
            if return_logprobs and comp.logprobs is not None:
                lp = []
                for step in comp.logprobs:
                    if not step:
                        lp.append(None)
                        continue
                    tok_id, info = next(iter(step.items()))
                    val = info.logprob if hasattr(info, "logprob") else float(info)
                    lp.append({"token_id": int(tok_id), "logprob": float(val)})
            results.append({
                "text": comp.text,
                "token_ids": list(comp.token_ids),
                "logprobs": lp,
            })
        return results


def _load_prompts(prompts_path: str) -> list[str]:
    # Two shapes: HF dataset on disk, or jsonl with {"article": ...} or {"prompt": ...}.
    if os.path.isdir(prompts_path):
        ds = load_from_disk(prompts_path)
        if "prompt" in ds.column_names:
            return [str(x) for x in ds["prompt"]]
        if "article" in ds.column_names:
            return [_build_chat_prompt(str(a)) for a in ds["article"]]
        raise ValueError(f"no 'prompt' or 'article' column in {prompts_path}")

    prompts = []
    with open(prompts_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" in row:
                prompts.append(row["prompt"])
            elif "article" in row:
                prompts.append(_build_chat_prompt(row["article"]))
            else:
                raise ValueError("jsonl rows need 'prompt' or 'article'")
    return prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--prompts_path", required=True)
    p.add_argument("--output_path", required=True)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=2048)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--return_logprobs", action="store_true")
    args = p.parse_args()

    prompts = _load_prompts(args.prompts_path)

    gen = VLLMGenerator(
        model_path=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
    )
    results = gen.generate(
        prompts,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        return_logprobs=args.return_logprobs,
    )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
