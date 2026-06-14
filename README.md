# DiSuSumDet

End-to-end RLHF post-training pipeline for news / article summarization.
Takes a 3B base model through the InstructGPT recipe — SFT, reward
modeling, and PPO with vLLM rollouts — and measures whether each stage
actually moves the needle on factual consistency and summary quality, or
just inflates the reward.

The point of the repo is to make the *whole loop* reproducible on a small
GPU budget: data curation → SFT → preference pair generation →
reward model → PPO → eval. No stage is a black box; each one has its
own script, config, and regression metrics.

## Pipeline

```
        SFT data            preference pairs           PPO prompts
            │                       │                       │
            ▼                       ▼                       ▼
    ┌──────────────┐        ┌──────────────┐       ┌──────────────┐
    │  Stage 1     │ ─────▶ │  Stage 2     │ ────▶ │  Stage 3     │
    │  SFT (LoRA)  │        │  Reward Model │      │  PPO + vLLM  │
    └──────┬───────┘        └──────┬───────┘       └──────┬───────┘
           │                       │                       │
           └──────────┬────────────┴───────────┬──────────┘
                     ▼                         ▼
              evaluation harness     training/serving check
              ROUGE-L · NLI · RM    PyTorch vs vLLM tokens
```

## Models

| Role           | Model                       | Notes                          |
| -------------- | --------------------------- | ------------------------------ |
| Policy         | Qwen2.5-3B-Instruct         | LoRA adapters during SFT + PPO |
| Reward model   | Qwen2.5-1.5B-Instruct       | Scalar head, Bradley-Terry     |
| Reference      | SFT checkpoint of the policy | Frozen, used for KL penalty    |
| Rollout engine | vLLM                        | Shares actor weights           |

The choice of two different sizes is deliberate. A smaller RM is cheaper
to host alongside the actor during PPO, and recent work
(LLaMA-2-Chat, Qwen-RLHF) reports a smaller RM still gives a usable
signal once you have enough preference data.

## Data

* **SFT** — ~50K instruction/response pairs filtered from CNN/DailyMail
  and XSum (length, perplexity, MinHash dedup, topic stratification).
* **Preference pairs** — ~45K pairs built by sampling 8 completions per
  prompt from the SFT model at varying temperatures, scoring them on
  factual consistency (NLI) and relevance (ROUGE-L), then taking
  top-vs-bottom with a 4:1 rejection-sampling ratio for the higher
  quality half.
* **PPO prompts** — 10K prompts held out from both SFT and RM splits to
  avoid leakage.

See [DATA_STRATEGY.md](DATA_STRATEGY.md) for the filtering criteria and
why each threshold was picked.

## Training stages

### Stage 1 — Supervised fine-tuning
TRL `SFTTrainer` with LoRA (rank 32, q/k/v/o), packing on,
completion-only loss masking via the assistant template. Either
DeepSpeed ZeRO-2 or FSDP `FULL_SHARD` — both configs are checked in.
Config in [`configs/sft_config.yaml`](configs/sft_config.yaml).

### Stage 2 — Reward model
Loaded from the SFT checkpoint, LM head replaced with a scalar head
(zero-init weights, small bias) so the initial reward is ~0.
Bradley-Terry pairwise loss, one epoch, ZeRO-3. After training the
reward outputs get normalized to ~zero mean / unit variance over the
SFT completions — keeps the PPO advantages on a sane scale.

### Stage 3 — PPO with vLLM rollouts
Four models live in memory: actor (trainable, LoRA), reference (frozen
SFT), reward (frozen), and critic (trainable). Rollouts go through vLLM
because HF `.generate` is the bottleneck. GAE λ=0.95, clip ε=0.2,
adaptive KL with target 0.02. Actor weights are synced to the vLLM
engine every PPO step.

## Evaluation

After every stage we run the same suite on a 500-prompt held-out set:

| Metric                       | What it catches                                       |
| ---------------------------- | ----------------------------------------------------- |
| ROUGE-1 / 2 / L              | Content overlap with reference summaries              |
| NLI factual consistency      | Hallucinations (entailment of summary by article)     |
| Reward model score           | Whether the RM trend actually goes up across stages   |
| Response length distribution | Catches length collapse and reward-hacked verbosity   |
| Perplexity (ref model)       | Catches degenerate / repetitive outputs               |
| LLM-as-judge win-rate        | Pairwise A/B between base / SFT / PPO checkpoints     |

There's also a training-serving consistency check that runs the same
prompt batch through PyTorch and through vLLM with the same sampling
params and reports the token agreement rate. Tokenizer or precision
mismatches usually show up here long before they reach prod.

## Repo layout

```
configs/            stage-wise YAML, deepspeed JSON, fsdp + vllm configs
data_preparation/   article filtering, preference pair generation, scorers
training/           SFT / RM / PPO trainer wrappers + callbacks
evaluation/         metrics, judge, reward-model validation, consistency
serving/            vLLM batch generation
scripts/            shell launchers for each stage
results/            generated tables, plots, training curves
```

## Running it

End-to-end on a single node:

```bash
bash scripts/run_full_pipeline.sh
```

Or stage by stage:

```bash
bash scripts/run_sft.sh
bash scripts/run_reward_model.sh
bash scripts/run_ppo.sh
bash scripts/run_eval.sh
```

Hardware-wise the configs assume 4× A100-80G as a comfortable default;
smaller setups need ZeRO-3 with CPU offload (see the comments in the
deepspeed configs).

## References

* Ouyang et al., *Training language models to follow instructions with
  human feedback* (InstructGPT), 2022
* Christiano et al., *Deep RL from Human Preferences*, 2017
* Schulman et al., *Proximal Policy Optimization Algorithms*, 2017
* Rafailov et al., *Direct Preference Optimization*, 2023 — DPO is the
  obvious next thing to try here, sketch in `notes/`
