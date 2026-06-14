import json
import random
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


SYSTEM_PROMPT = (
    "You are a news summarization assistant. "
    "Generate concise, factually accurate summaries."
)


def _format_for_rm(tokenizer, prompt: str, response: str, max_len: int = 2048):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Summarize the following article:\n\n{prompt}"},
        {"role": "assistant", "content": response},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return tokenizer(
        text,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )


def _score_batch(model, tokenizer, pairs, device, max_len=2048):
    scores = []
    model.eval()
    with torch.no_grad():
        for prompt, response in pairs:
            enc = _format_for_rm(tokenizer, prompt, response, max_len)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            scores.append(out.logits.squeeze().float().item())
    return scores


def normalize_reward_model(
    model_path: str,
    prompts: List[str],
    num_samples: int = 512,
    sft_model_path: str = "checkpoints/sft",
    output_path: str = "checkpoints/reward_model/normalization.json",
) -> dict:
    from serving.vllm_inference import VLLMGenerator

    rng = random.Random(42)
    if len(prompts) > num_samples:
        sampled = rng.sample(list(prompts), num_samples)
    else:
        sampled = list(prompts)

    gen = VLLMGenerator(
        model_path=sft_model_path,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
    )
    completions = gen.generate(sampled)
    try:
        gen.close()
    except Exception:
        pass
    del gen
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=1,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id

    pairs = list(zip(sampled, completions))
    scores = _score_batch(model, tokenizer, pairs, device)

    t = torch.tensor(scores, dtype=torch.float64)
    mean = float(t.mean().item())
    std = float(t.std(unbiased=False).item())
    if std < 1e-6:
        std = 1.0

    payload = {
        "mean": mean,
        "std": std,
        "n": len(scores),
        "sft_model_path": sft_model_path,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    del model
    torch.cuda.empty_cache()
    return payload


def load_normalization(path: str) -> Tuple[float, float]:
    with open(path) as f:
        d = json.load(f)
    return float(d["mean"]), float(d["std"])
