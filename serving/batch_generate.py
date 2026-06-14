import argparse
import json
import os

from serving.vllm_inference import VLLMGenerator


_GEN_CACHE: dict[str, VLLMGenerator] = {}


def _get_generator(model_path: str, **init_kwargs) -> VLLMGenerator:
    # Reuse the vLLM engine across calls in the same process.
    key = model_path
    if key not in _GEN_CACHE:
        _GEN_CACHE[key] = VLLMGenerator(model_path=model_path, **init_kwargs)
    return _GEN_CACHE[key]


def batch_generate(model_path: str, prompts: list[str], **sampling_kwargs) -> list[str]:
    init_keys = {
        "tensor_parallel_size",
        "gpu_memory_utilization",
        "max_model_len",
        "dtype",
    }
    init_kwargs = {k: sampling_kwargs.pop(k) for k in list(sampling_kwargs) if k in init_keys}
    gen = _get_generator(model_path, **init_kwargs)
    outs = gen.generate(prompts, **sampling_kwargs)
    return [o["text"] for o in outs]


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--prompts_path", required=True)
    p.add_argument("--output_path", required=True)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    rows = _read_jsonl(args.prompts_path)
    prompts = []
    for r in rows:
        if "prompt" not in r:
            raise ValueError("each jsonl row needs a 'prompt' field")
        prompts.append(r["prompt"])

    texts = batch_generate(
        args.model_path,
        prompts,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        for row, txt in zip(rows, texts):
            out = dict(row)
            out["completion"] = txt
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
