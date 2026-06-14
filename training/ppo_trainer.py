from __future__ import annotations

import argparse
import functools
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

try:
    import wandb
except Exception:
    wandb = None

try:
    from accelerate import Accelerator
    from accelerate import FullyShardedDataParallelPlugin
    from torch.distributed.fsdp import ShardingStrategy
except Exception:
    Accelerator = None
    FullyShardedDataParallelPlugin = None
    ShardingStrategy = None

try:
    from vllm import LLM, SamplingParams
except Exception:
    LLM = None
    SamplingParams = None


SYSTEM_PROMPT = (
    "You are a news summarization assistant. "
    "Generate concise, factually accurate summaries."
)


def _wandb_alive() -> bool:
    return wandb is not None and getattr(wandb, "run", None) is not None


def _get_qwen_block():
    # transformer block class used for FSDP auto-wrap
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
    return Qwen2DecoderLayer


# ---------------------------------------------------------------------------
# vLLM rollout engine
# ---------------------------------------------------------------------------

class VLLMRolloutEngine:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.55,
        max_model_len: int = 4096,
        dtype: str = "bfloat16",
        seed: int = 42,
    ):
        if LLM is None:
            raise RuntimeError("vllm not installed")
        self.model_path = model_path
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            seed=seed,
            enable_lora=False,
        )

    def generate(self, prompts: list[str], sampling_params) -> list[dict]:
        outs = self.llm.generate(prompts, sampling_params)
        results = []
        for o in outs:
            comp = o.outputs[0]
            # logprobs may be None if not requested
            lp = []
            if comp.logprobs is not None:
                for tok_id, step_lp in zip(comp.token_ids, comp.logprobs):
                    # step_lp is a dict[int, Logprob]
                    entry = step_lp.get(tok_id)
                    lp.append(float(entry.logprob) if entry is not None else 0.0)
            results.append(
                {
                    "token_ids": list(comp.token_ids),
                    "logprobs": lp,
                    "text": comp.text,
                }
            )
        return results

    def sync_weights_from(self, actor_model, tokenizer=None):
        # TODO: vLLM's in-process weight-update API is moving target across versions;
        # the fast path uses model_executor.model.load_weights with a name->tensor
        # iterator. When that surface changes we fall back to dumping the merged
        # adapter to disk and re-instantiating, which is slow but reliable.
        merged = self._merge_actor(actor_model)
        try:
            executor = self.llm.llm_engine.model_executor
            driver = executor.driver_worker.model_runner.model
            named = list(merged.state_dict().items())
            driver.load_weights(iter([(k, v) for k, v in named]))
            return
        except Exception:
            pass

        tmp = Path(tempfile.mkdtemp(prefix="ppo_actor_"))
        try:
            merged.save_pretrained(tmp)
            if tokenizer is not None:
                tokenizer.save_pretrained(tmp)
            # blow away old engine, build a new one
            del self.llm
            torch.cuda.empty_cache()
            self.llm = LLM(
                model=str(tmp),
                tensor_parallel_size=1,
                gpu_memory_utilization=0.55,
                max_model_len=4096,
                dtype="bfloat16",
                enable_lora=False,
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _merge_actor(self, actor_model):
        # peft merge_and_unload returns a plain HF model with adapters folded in
        m = actor_model
        if hasattr(m, "module"):
            m = m.module
        if isinstance(m, PeftModel):
            return m.merge_and_unload()
        return m


# ---------------------------------------------------------------------------
# math bits
# ---------------------------------------------------------------------------

def compute_per_token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_start: torch.Tensor,
) -> torch.Tensor:
    # returns log p(x_t | x_<t) only for response positions, zero-padded for prompt
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # mask prompt positions; response_start is the index of the first response token
    pos = torch.arange(token_lp.size(1), device=token_lp.device).unsqueeze(0)
    keep = pos >= (response_start.unsqueeze(1) - 1)
    keep = keep & (attention_mask[:, 1:].bool())
    return token_lp * keep.float()


def compute_kl_per_token(
    actor_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
) -> torch.Tensor:
    # token-level KL approximation: log p_actor - log p_ref
    return actor_logprobs - ref_logprobs


def compute_gae_advantages(
    rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    # rewards, values, mask: (B, T) -- T is response length
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    # append a zero value for V_{T+1}
    values_ext = torch.cat([values, torch.zeros(B, 1, device=values.device, dtype=values.dtype)], dim=1)
    for t in reversed(range(T)):
        next_v = values_ext[:, t + 1] * mask[:, t]
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        last_gae = delta + gamma * lam * mask[:, t] * last_gae
        advantages[:, t] = last_gae
    returns = advantages + values
    return advantages, returns


# ---------------------------------------------------------------------------
# adaptive KL
# ---------------------------------------------------------------------------

class AdaptiveKLController:
    def __init__(self, init_beta: float, target_kl: float):
        self.beta = float(init_beta)
        self.target = float(target_kl)

    def update(self, current_kl: float) -> None:
        if not math.isfinite(current_kl):
            return
        if current_kl > self.target * 1.5:
            self.beta *= 1.5
        elif current_kl < self.target / 1.5:
            self.beta /= 1.5
        self.beta = max(1e-4, min(1.0, self.beta))


# ---------------------------------------------------------------------------
# critic: shared backbone + scalar head (LoRA on the backbone)
# ---------------------------------------------------------------------------

class CriticModel(nn.Module):
    def __init__(self, base_model_path: str):
        super().__init__()
        self.backbone = AutoModelForSequenceClassification.from_pretrained(
            base_model_path,
            num_labels=1,
            torch_dtype=torch.bfloat16,
        )

    def forward(self, input_ids, attention_mask):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # per-token value head: project last hidden states through the scalar head
        hs = out.hidden_states[-1]  # (B, T, H)
        head = self.backbone.score if hasattr(self.backbone, "score") else self.backbone.classifier
        # apply head per-position
        values = head(hs).squeeze(-1)  # (B, T)
        return values


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    actor_model_path: str
    reward_model_path: str
    reference_model_path: str
    ppo_prompt_dataset: str
    output_dir: str = "checkpoints/ppo"
    total_steps: int = 1500
    rollout_batch_size: int = 128
    mini_batch_size: int = 32
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    gae_lambda: float = 0.95
    gamma: float = 1.0
    init_kl_coef: float = 0.01
    target_kl: float = 0.02
    actor_lr: float = 1e-5
    critic_lr: float = 5e-5
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    max_prompt_len: int = 1536
    vllm: dict = field(default_factory=dict)
    seed: int = 42
    save_every: int = 200
    sync_every: int = 1  # sync vllm from actor every N optimizer steps
    reward_norm_path: str | None = None


class PPOTrainerNoFrills:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        os.makedirs(cfg.output_dir, exist_ok=True)
        torch.manual_seed(cfg.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.actor_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.rm_tokenizer = AutoTokenizer.from_pretrained(cfg.reward_model_path)
        if self.rm_tokenizer.pad_token is None:
            self.rm_tokenizer.pad_token = self.rm_tokenizer.eos_token

        self.accelerator = self._build_accelerator()

        self.actor = self._build_actor(cfg.actor_model_path)
        self.critic = self._build_critic(cfg.reward_model_path)
        self.reference = self._build_reference(cfg.reference_model_path)
        self.reward_model, self.reward_shift, self.reward_scale = self._build_reward(cfg.reward_model_path)

        self.actor_opt = torch.optim.AdamW(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=cfg.actor_lr,
            betas=(0.9, 0.95),
        )
        self.critic_opt = torch.optim.AdamW(
            [p for p in self.critic.parameters() if p.requires_grad],
            lr=cfg.critic_lr,
            betas=(0.9, 0.95),
        )

        self.actor, self.actor_opt = self.accelerator.prepare(self.actor, self.actor_opt)
        self.critic, self.critic_opt = self.accelerator.prepare(self.critic, self.critic_opt)

        self.kl_ctl = AdaptiveKLController(cfg.init_kl_coef, cfg.target_kl)

        self.rollout = None
        if self.accelerator.is_main_process:
            self.rollout = VLLMRolloutEngine(
                model_path=cfg.actor_model_path,
                tensor_parallel_size=cfg.vllm.get("tensor_parallel_size", 1),
                gpu_memory_utilization=cfg.vllm.get("gpu_memory_utilization", 0.55),
                max_model_len=cfg.vllm.get("max_model_len", 4096),
                seed=cfg.seed,
            )

        self.prompts = self._load_prompts(cfg.ppo_prompt_dataset)
        self.prompt_idx = 0
        self.global_step = 0

        if self.accelerator.is_main_process and wandb is not None and not _wandb_alive():
            try:
                wandb.init(project="rlhf-summ", name="ppo", config=vars(cfg))
            except Exception:
                pass

    # ---- builders ----

    def _build_accelerator(self):
        if Accelerator is None:
            # fall back to vanilla — runs single-gpu without sharding
            class _Stub:
                is_main_process = True
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                def prepare(self, *xs):
                    return xs if len(xs) > 1 else xs[0]
                def backward(self, loss): loss.backward()
                def unwrap_model(self, m): return m
                def wait_for_everyone(self): pass
                def gather(self, x): return x
            return _Stub()

        block_cls = _get_qwen_block()
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={block_cls})
        fsdp_plugin = FullyShardedDataParallelPlugin(
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=policy,
            use_orig_params=True,
            cpu_offload=False,
        )
        return Accelerator(fsdp_plugin=fsdp_plugin, mixed_precision="bf16")

    def _build_actor(self, path: str) -> nn.Module:
        base = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
        base.config.use_cache = False
        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        m = get_peft_model(base, lora)
        m.print_trainable_parameters()
        return m

    def _build_critic(self, path: str) -> nn.Module:
        m = CriticModel(path)
        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="FEATURE_EXTRACTION",
        )
        m.backbone = get_peft_model(m.backbone, lora)
        # head stays trainable
        head = m.backbone.score if hasattr(m.backbone, "score") else m.backbone.classifier
        for p in head.parameters():
            p.requires_grad = True
        return m

    def _build_reference(self, path: str) -> nn.Module:
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
        m.config.use_cache = False
        for p in m.parameters():
            p.requires_grad = False
        m.eval()
        m = m.to(self.accelerator.device)
        return m

    def _build_reward(self, path: str):
        m = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=1, torch_dtype=torch.bfloat16
        )
        for p in m.parameters():
            p.requires_grad = False
        m.eval()
        m = m.to(self.accelerator.device)
        shift, scale = 0.0, 1.0
        norm_path = Path(path) / "normalization.json"
        if norm_path.exists():
            try:
                d = json.loads(norm_path.read_text())
                shift = float(d.get("shift", d.get("mean", 0.0)))
                scale = float(d.get("scale", d.get("std", 1.0))) or 1.0
            except Exception:
                pass
        return m, shift, scale

    def _load_prompts(self, path: str) -> list[str]:
        ds = load_from_disk(path)
        if hasattr(ds, "column_names") and "prompt" in ds.column_names:
            return list(ds["prompt"])
        split = list(ds.keys())[0]
        return list(ds[split]["prompt"])

    # ---- rollout helpers ----

    def _format_prompt(self, article: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Summarize the following article:\n\n{article}"},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _next_batch(self) -> list[str]:
        n = self.cfg.rollout_batch_size
        if self.prompt_idx + n > len(self.prompts):
            self.prompt_idx = 0
        batch = self.prompts[self.prompt_idx : self.prompt_idx + n]
        self.prompt_idx += n
        return [self._format_prompt(p) for p in batch]

    def _vllm_rollout(self, prompts: list[str]) -> list[dict]:
        if SamplingParams is None or self.rollout is None:
            raise RuntimeError("vllm rollout unavailable on this process")
        sp = SamplingParams(
            n=1,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            max_tokens=self.cfg.max_new_tokens,
            logprobs=1,
            stop_token_ids=[self.tokenizer.eos_token_id],
        )
        return self.rollout.generate(prompts, sp)

    def _score_rewards(self, prompt_texts: list[str], response_texts: list[str]) -> torch.Tensor:
        scores = []
        device = self.accelerator.device
        bs = 4
        with torch.no_grad():
            for i in range(0, len(prompt_texts), bs):
                pchunk = prompt_texts[i : i + bs]
                rchunk = response_texts[i : i + bs]
                texts = []
                for p, r in zip(pchunk, rchunk):
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Summarize the following article:\n\n{p}"},
                        {"role": "assistant", "content": r},
                    ]
                    texts.append(self.rm_tokenizer.apply_chat_template(messages, tokenize=False))
                enc = self.rm_tokenizer(
                    texts, padding=True, truncation=True, max_length=2048, return_tensors="pt"
                ).to(device)
                out = self.reward_model(**enc)
                s = out.logits.squeeze(-1).float()
                s = (s - self.reward_shift) / self.reward_scale
                scores.append(s.cpu())
        return torch.cat(scores, dim=0)

    def _pack_sequences(self, prompts: list[str], rollouts: list[dict]):
        # build padded (prompt + response) tensors plus a response mask
        pad = self.tokenizer.pad_token_id
        device = self.accelerator.device
        seqs = []
        resp_starts = []
        resp_lens = []
        for p_text, r in zip(prompts, rollouts):
            p_ids = self.tokenizer(p_text, add_special_tokens=False)["input_ids"]
            if len(p_ids) > self.cfg.max_prompt_len:
                p_ids = p_ids[-self.cfg.max_prompt_len :]
            r_ids = list(r["token_ids"])
            resp_starts.append(len(p_ids))
            resp_lens.append(len(r_ids))
            seqs.append(p_ids + r_ids)

        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_len), pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
        resp_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[i, : len(s)] = 1
            rs = resp_starts[i]
            resp_mask[i, rs : rs + resp_lens[i]] = 1
        return (
            input_ids.to(device),
            attn.to(device),
            resp_mask.to(device),
            torch.tensor(resp_starts, dtype=torch.long, device=device),
            torch.tensor(resp_lens, dtype=torch.long, device=device),
        )

    # ---- one PPO step ----

    def one_step(self) -> dict[str, float]:
        cfg = self.cfg
        self.actor.eval()
        self.critic.eval()

        # 1. sample prompts and roll out via vLLM on the main process
        prompt_texts = self._next_batch()
        if self.accelerator.is_main_process:
            rollouts = self._vllm_rollout(prompt_texts)
        else:
            rollouts = None
        self.accelerator.wait_for_everyone()
        # broadcast not strictly needed if every rank generates; for now assume
        # main-only generation and the same prompts get processed across ranks
        if rollouts is None:
            # other ranks regenerate against the same prompts as a fallback;
            # in practice the vLLM engine should live on rank 0 and pad/scatter
            rollouts = self._vllm_rollout(prompt_texts) if self.rollout is not None else []
        response_texts = [r["text"] for r in rollouts]

        # 2. reward (raw articles, not chat-formatted prompts, go into the RM)
        raw_articles = self.prompts[
            max(0, self.prompt_idx - cfg.rollout_batch_size) : self.prompt_idx
        ]
        if len(raw_articles) != len(response_texts):
            raw_articles = raw_articles[: len(response_texts)]
        rewards_scalar = self._score_rewards(raw_articles, response_texts).to(self.accelerator.device)

        # 3. pack into tensors
        input_ids, attn, resp_mask, resp_starts, resp_lens = self._pack_sequences(
            prompt_texts, rollouts
        )

        # 4. compute reference and actor logprobs (no grad pass first)
        with torch.no_grad():
            ref_lp_full = compute_per_token_logprobs(
                self.reference, input_ids, attn, resp_starts
            )
            old_lp_full = compute_per_token_logprobs(
                self.accelerator.unwrap_model(self.actor), input_ids, attn, resp_starts
            )
            old_values_full = self.critic(input_ids=input_ids, attention_mask=attn)

        # slice to response region only -- arrays are (B, T-1) after the shift
        # response mask on the targets line shifts left by one
        target_mask = resp_mask[:, 1:].float()

        # 5. KL penalty per token + reward at last response position
        kl_per_token = compute_kl_per_token(old_lp_full, ref_lp_full) * target_mask
        beta = self.kl_ctl.beta

        # find last response position per row
        T_minus_1 = target_mask.size(1)
        token_rewards = -beta * kl_per_token
        last_idx = (target_mask.cumsum(dim=1) == target_mask.sum(dim=1, keepdim=True)) & (target_mask > 0)
        # add scalar reward at the last response token
        scalar = rewards_scalar.unsqueeze(1).expand_as(token_rewards) * last_idx.float()
        token_rewards = token_rewards + scalar

        # 6. GAE on the response slice
        # critic values: align to token-rewards shape (shift by one to match targets)
        values_aligned = old_values_full[:, 1:] * target_mask
        advantages, returns = compute_gae_advantages(
            token_rewards, values_aligned, target_mask,
            gamma=cfg.gamma, lam=cfg.gae_lambda,
        )

        # advantage whitening over valid positions only
        adv_flat = advantages[target_mask.bool()]
        if adv_flat.numel() > 1:
            advantages = (advantages - adv_flat.mean()) / (adv_flat.std() + 1e-8)
        advantages = advantages * target_mask

        # 7. ppo updates
        self.actor.train()
        self.critic.train()

        B = input_ids.size(0)
        mb = cfg.mini_batch_size
        indices = torch.randperm(B)

        policy_losses, value_losses, entropies, clip_fracs, approx_kls, grad_norms = [], [], [], [], [], []

        for _ in range(cfg.ppo_epochs):
            for start in range(0, B, mb):
                sel = indices[start : start + mb]
                ids_b = input_ids[sel]
                attn_b = attn[sel]
                rs_b = resp_starts[sel]
                old_lp_b = old_lp_full[sel].detach()
                adv_b = advantages[sel].detach()
                ret_b = returns[sel].detach()
                mask_b = target_mask[sel]

                # actor forward
                out = self.actor(input_ids=ids_b, attention_mask=attn_b, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                log_probs = F.log_softmax(logits, dim=-1)
                targets = ids_b[:, 1:]
                new_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask_b

                # entropy on response positions
                with torch.no_grad():
                    probs = log_probs.exp()
                    ent_token = -(probs * log_probs).sum(-1)
                    ent_mean = (ent_token * mask_b).sum() / mask_b.sum().clamp_min(1.0)

                ratio = torch.exp(new_lp - old_lp_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b
                pg = -torch.min(surr1, surr2)
                pg = (pg * mask_b).sum() / mask_b.sum().clamp_min(1.0)

                # critic forward
                values_b = self.critic(input_ids=ids_b, attention_mask=attn_b)[:, 1:]
                v_loss = ((values_b - ret_b) ** 2) * mask_b
                v_loss = 0.5 * v_loss.sum() / mask_b.sum().clamp_min(1.0)

                loss = pg + 0.5 * v_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                self.accelerator.backward(loss)
                gn_a = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.actor.parameters() if p.requires_grad], 1.0
                )
                gn_c = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.critic.parameters() if p.requires_grad], 1.0
                )
                self.actor_opt.step()
                self.critic_opt.step()

                with torch.no_grad():
                    clipped = ((ratio - 1.0).abs() > cfg.clip_eps).float()
                    clip_frac = (clipped * mask_b).sum() / mask_b.sum().clamp_min(1.0)
                    ak = ((old_lp_b - new_lp) * mask_b).sum() / mask_b.sum().clamp_min(1.0)

                policy_losses.append(float(pg.detach()))
                value_losses.append(float(v_loss.detach()))
                entropies.append(float(ent_mean))
                clip_fracs.append(float(clip_frac))
                approx_kls.append(float(ak))
                grad_norms.append(float(gn_a))

        # 8. adaptive KL update
        mean_kl = (kl_per_token.sum(dim=1) / target_mask.sum(dim=1).clamp_min(1.0)).mean().item()
        self.kl_ctl.update(mean_kl)

        # 9. explained variance for the critic
        with torch.no_grad():
            valid = target_mask.bool()
            v_pred = values_aligned[valid]
            v_true = returns[valid]
            var_y = v_true.var() + 1e-8
            ev = 1.0 - ((v_true - v_pred).var() / var_y)
            ev = float(ev)

        metrics = {
            "step": self.global_step,
            "reward/mean": float(rewards_scalar.mean()),
            "reward/std": float(rewards_scalar.std()) if rewards_scalar.numel() > 1 else 0.0,
            "kl/mean": mean_kl,
            "kl/beta": float(self.kl_ctl.beta),
            "policy/entropy": sum(entropies) / max(1, len(entropies)),
            "policy/clip_fraction": sum(clip_fracs) / max(1, len(clip_fracs)),
            "policy/approx_kl": sum(approx_kls) / max(1, len(approx_kls)),
            "policy/loss": sum(policy_losses) / max(1, len(policy_losses)),
            "value/loss": sum(value_losses) / max(1, len(value_losses)),
            "value/explained_variance": ev,
            "grad_norm": sum(grad_norms) / max(1, len(grad_norms)),
            "lr": self.actor_opt.param_groups[0]["lr"],
        }

        if self.accelerator.is_main_process and _wandb_alive():
            wandb.log(metrics, step=self.global_step)

        # 10. resync vLLM weights from actor
        if self.accelerator.is_main_process and self.rollout is not None:
            if self.global_step % max(1, cfg.sync_every) == 0:
                self.rollout.sync_weights_from(
                    self.accelerator.unwrap_model(self.actor), self.tokenizer
                )

        return metrics

    # ---- driver loop ----

    def train(self, total_steps: int | None = None) -> None:
        steps = total_steps or self.cfg.total_steps
        for _ in range(steps):
            m = self.one_step()
            self.global_step += 1
            if self.accelerator.is_main_process:
                print(
                    f"step {self.global_step:4d} "
                    f"reward={m['reward/mean']:.3f} "
                    f"kl={m['kl/mean']:.4f} beta={m['kl/beta']:.4f} "
                    f"pg={m['policy/loss']:.4f} v={m['value/loss']:.4f}"
                )
            if self.global_step % self.cfg.save_every == 0:
                self._save(f"step_{self.global_step}")

        self._save("final")
        if self.accelerator.is_main_process and _wandb_alive():
            wandb.finish()

    def _save(self, tag: str) -> None:
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return
        out = Path(self.cfg.output_dir) / tag
        out.mkdir(parents=True, exist_ok=True)
        actor = self.accelerator.unwrap_model(self.actor)
        actor.save_pretrained(out / "actor")
        self.tokenizer.save_pretrained(out / "actor")
        critic = self.accelerator.unwrap_model(self.critic)
        # save critic backbone (with LoRA) and head separately for sanity
        try:
            critic.backbone.save_pretrained(out / "critic")
        except Exception:
            torch.save(critic.state_dict(), out / "critic_state.pt")
        with open(out / "kl_state.json", "w") as f:
            json.dump({"beta": self.kl_ctl.beta, "target": self.kl_ctl.target}, f)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def _cfg_from_yaml(path: str) -> PPOConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return PPOConfig(
        actor_model_path=raw["actor_model_path"],
        reward_model_path=raw["reward_model_path"],
        reference_model_path=raw["reference_model_path"],
        ppo_prompt_dataset=raw["ppo_prompt_dataset"],
        output_dir=raw.get("output_dir", "checkpoints/ppo"),
        total_steps=raw.get("total_steps", 1500),
        rollout_batch_size=raw.get("rollout_batch_size", 128),
        mini_batch_size=raw.get("mini_batch_size", 32),
        ppo_epochs=raw.get("ppo_epochs", 4),
        clip_eps=raw.get("clip_eps", 0.2),
        gae_lambda=raw.get("gae_lambda", 0.95),
        gamma=raw.get("gamma", 1.0),
        init_kl_coef=raw.get("init_kl_coef", 0.01),
        target_kl=raw.get("target_kl", 0.02),
        actor_lr=float(raw.get("actor_lr", 1e-5)),
        critic_lr=float(raw.get("critic_lr", 5e-5)),
        max_new_tokens=raw.get("max_new_tokens", 512),
        temperature=raw.get("temperature", 0.7),
        top_p=raw.get("top_p", 0.9),
        max_prompt_len=raw.get("max_prompt_len", 1536),
        vllm=raw.get("vllm", {}),
        seed=raw.get("seed", 42),
        save_every=raw.get("save_every", 200),
        sync_every=raw.get("sync_every", 1),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = _cfg_from_yaml(args.config)
    trainer = PPOTrainerNoFrills(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
