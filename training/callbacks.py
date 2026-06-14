from __future__ import annotations

import collections
from typing import Any, Iterable

import torch
from transformers import TrainerCallback

try:
    import wandb
except Exception:
    wandb = None


def _wandb_alive() -> bool:
    return wandb is not None and getattr(wandb, "run", None) is not None


class WandbMetricsCallback(TrainerCallback):
    def __init__(self, moving_window: int = 50):
        self._loss_window = collections.deque(maxlen=moving_window)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not _wandb_alive() or not logs:
            return
        payload = {}
        if "loss" in logs:
            self._loss_window.append(float(logs["loss"]))
            payload["train/loss"] = float(logs["loss"])
            if len(self._loss_window) > 0:
                payload["train/loss_ma"] = sum(self._loss_window) / len(self._loss_window)
        if "learning_rate" in logs:
            payload["train/learning_rate"] = float(logs["learning_rate"])
        if "grad_norm" in logs:
            payload["train/gradient_norm"] = float(logs["grad_norm"])
        if payload:
            payload["train/global_step"] = state.global_step
            wandb.log(payload, step=state.global_step)


class GenerationCallback(TrainerCallback):
    # samples N prompts on save and logs greedy completions to a wandb table
    def __init__(
        self,
        tokenizer,
        eval_prompts: Iterable[str] | None = None,
        num_samples: int = 4,
        max_new_tokens: int = 256,
    ):
        self.tokenizer = tokenizer
        self.eval_prompts = list(eval_prompts) if eval_prompts is not None else []
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens

    def _get_prompts(self, kwargs: dict[str, Any]) -> list[str]:
        prompts = kwargs.get("eval_prompts") or self.eval_prompts
        if not prompts:
            eval_ds = kwargs.get("eval_dataset")
            if eval_ds is not None and len(eval_ds) > 0:
                col = "prompt" if "prompt" in eval_ds.column_names else eval_ds.column_names[0]
                prompts = [eval_ds[i][col] for i in range(min(self.num_samples, len(eval_ds)))]
        return list(prompts)[: self.num_samples]

    def on_save(self, args, state, control, **kwargs):
        if not _wandb_alive():
            return
        model = kwargs.get("model")
        if model is None:
            return
        prompts = self._get_prompts(kwargs)
        if not prompts:
            return

        was_training = model.training
        model.eval()
        rows = []
        device = next(model.parameters()).device
        with torch.no_grad():
            for p in prompts:
                inputs = self.tokenizer(p, return_tensors="pt", truncation=True, max_length=2048).to(device)
                out = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=0.0,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
                gen = out[0, inputs["input_ids"].shape[1]:]
                text = self.tokenizer.decode(gen, skip_special_tokens=True)
                rows.append([state.global_step, p, text])
        if was_training:
            model.train()

        table = wandb.Table(columns=["step", "prompt", "completion"], data=rows)
        wandb.log({f"samples/step_{state.global_step}": table}, step=state.global_step)
