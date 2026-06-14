import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential


JUDGE_PROMPT = """Compare two candidate summaries of the same article. Pick the one that is more factually accurate to the source and more concise. If they are roughly equivalent, call it a tie.

Article / instruction:
{prompt}

Summary A:
{a}

Summary B:
{b}

Respond on two lines, no extra text:
Line 1: a single letter, one of A, B, or T (tie).
Line 2: a one-line reason (max 20 words).
"""


def _parse(text: str) -> Optional[str]:
    if not text:
        return None
    first = text.strip().splitlines()[0].strip().upper()
    # strip punctuation/quotes
    first = re.sub(r"[^A-Z]", "", first)
    if first in ("A", "B", "T"):
        return first
    # sometimes models say "ANSWER: A"
    m = re.search(r"\b([ABT])\b", text.strip().upper())
    if m:
        return m.group(1)
    return None


def _make_client(api_key_env: str):
    from openai import OpenAI

    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"missing env var {api_key_env}")
    return OpenAI(api_key=key)


def _judge_one(client, model: str, prompt: str, a: str, b: str) -> Optional[str]:
    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=1, max=30))
    def _call():
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(prompt=prompt, a=a, b=b)}],
            temperature=0.0,
            max_tokens=80,
        )
        return resp.choices[0].message.content

    try:
        return _parse(_call())
    except Exception:
        return None


def _bootstrap_ci(wins: np.ndarray, n_boot: int = 2000, seed: int = 0):
    # wins is 0/1 for "A won" (ties counted as 0.5)
    rng = np.random.default_rng(seed)
    n = len(wins)
    if n == 0:
        return (0.0, 0.0)
    samples = rng.choice(wins, size=(n_boot, n), replace=True).mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def pairwise_winrate(
    prompts: list[str],
    outputs_a: list[str],
    outputs_b: list[str],
    judge_model: str = "gpt-4o-mini",
    api_key_env: str = "OPENAI_API_KEY",
    max_concurrency: int = 8,
    position_swap: bool = True,
) -> dict:
    assert len(prompts) == len(outputs_a) == len(outputs_b)
    client = _make_client(api_key_env)

    # build jobs: (idx, swapped, prompt, side_a_text, side_b_text)
    jobs = []
    for i, (p, a, b) in enumerate(zip(prompts, outputs_a, outputs_b)):
        jobs.append((i, False, p, a, b))
        if position_swap:
            jobs.append((i, True, p, b, a))

    raw = [None] * len(jobs)

    def _work(job):
        idx, swapped, p, sa, sb = job
        return idx, swapped, _judge_one(client, judge_model, p, sa, sb)

    with ThreadPoolExecutor(max_workers=max_concurrency) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        k = 0
        for fut in as_completed(futs):
            idx, swapped, verdict = fut.result()
            raw[k] = (idx, swapped, verdict)
            k += 1

    # aggregate per-prompt -> turn each raw verdict into A/B/T from the
    # *original* perspective (A == outputs_a)
    n = len(prompts)
    per_prompt = [[] for _ in range(n)]
    for idx, swapped, v in raw:
        if v is None:
            per_prompt[idx].append("T")  # malformed = tie
            continue
        if swapped:
            if v == "A":
                per_prompt[idx].append("B")
            elif v == "B":
                per_prompt[idx].append("A")
            else:
                per_prompt[idx].append("T")
        else:
            per_prompt[idx].append(v)

    win_a = win_b = tie = 0
    wins_for_ci = []  # A's score per prompt in [0,1]
    for verdicts in per_prompt:
        a_pts = sum(1 for x in verdicts if x == "A")
        b_pts = sum(1 for x in verdicts if x == "B")
        if a_pts > b_pts:
            win_a += 1
            wins_for_ci.append(1.0)
        elif b_pts > a_pts:
            win_b += 1
            wins_for_ci.append(0.0)
        else:
            tie += 1
            wins_for_ci.append(0.5)

    total = max(n, 1)
    win_rate_a = (win_a + 0.5 * tie) / total
    ci_lo, ci_hi = _bootstrap_ci(np.array(wins_for_ci))

    return {
        "n": n,
        "win_a": win_a,
        "win_b": win_b,
        "tie": tie,
        "win_rate_a": win_rate_a,
        "win_rate_a_ci95": [ci_lo, ci_hi],
        "judge_model": judge_model,
        "position_swap": position_swap,
    }


def _load_json_list(path: str):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    return list(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts_path", required=True)
    ap.add_argument("--outputs_a_path", required=True)
    ap.add_argument("--outputs_b_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--num_samples", type=int, default=100)
    ap.add_argument("--judge_model", default="gpt-4o-mini")
    ap.add_argument("--api_key_env", default="OPENAI_API_KEY")
    ap.add_argument("--max_concurrency", type=int, default=8)
    ap.add_argument("--no_position_swap", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prompts = _load_json_list(args.prompts_path)
    a = _load_json_list(args.outputs_a_path)
    b = _load_json_list(args.outputs_b_path)
    m = min(len(prompts), len(a), len(b))
    prompts, a, b = prompts[:m], a[:m], b[:m]

    if args.num_samples and args.num_samples < m:
        rng = random.Random(args.seed)
        idxs = rng.sample(range(m), args.num_samples)
        prompts = [prompts[i] for i in idxs]
        a = [a[i] for i in idxs]
        b = [b[i] for i in idxs]

    result = pairwise_winrate(
        prompts=prompts,
        outputs_a=a,
        outputs_b=b,
        judge_model=args.judge_model,
        api_key_env=args.api_key_env,
        max_concurrency=args.max_concurrency,
        position_swap=not args.no_position_swap,
    )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
