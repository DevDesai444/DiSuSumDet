from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

from training.callbacks import GenerationCallback, WandbMetricsCallback

RESPONSE_TEMPLATE = "<|im_start|>assistant\n"


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _build_lora(cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=cfg.get("r", 32),
        lora_alpha=cfg.get("alpha", 64),
        lora_dropout=cfg.get("dropout", 0.05),
        target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _sanity_check_masking(dataset, collator, tokenizer):
    # decode a batch to confirm masked region ends at the assistant header
    sample = [dataset[i] for i in range(min(2, len(dataset)))]
    batch = collator(sample)
    labels = batch["labels"]
    input_ids = batch["input_ids"]
    for row_idx in range(labels.shape[0]):
        row = labels[row_idx]
        non_masked = (row != -100).nonzero(as_tuple=True)[0]
        if len(non_masked) == 0:
            print(f"[warn] row {row_idx} fully masked, check response_template")
            continue
        first = non_masked[0].item()
        prefix = tokenizer.decode(input_ids[row_idx, max(0, first - 6):first + 1])
        if "assistant" not in prefix:
            print(f"[warn] first unmasked token does not look like assistant turn: {prefix!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = _load_yaml(args.config)

    model_name = cfg.get("model_name", "Qwen/Qwen2.5-3B-Instruct")
    dataset_path = cfg.get("dataset_path", "data/sft_dataset")
    output_dir = cfg.get("output_dir", "checkpoints/sft")
    max_seq_len = int(cfg.get("max_seq_length", 2048))

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
    )
    model.config.use_cache = False

    lora_cfg = _build_lora(cfg.get("lora", {}))
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = load_from_disk(dataset_path)
    if "train" in ds.column_names if hasattr(ds, "column_names") else False:
        # DatasetDict path
        train_ds = ds["train"]
        eval_ds = ds.get("validation", ds.get("test"))
    else:
        train_ds = ds["train"] if hasattr(ds, "keys") and "train" in ds.keys() else ds
        eval_ds = ds["validation"] if hasattr(ds, "keys") and "validation" in ds.keys() else None

    collator = DataCollatorForCompletionOnlyLM(
        response_template=RESPONSE_TEMPLATE,
        tokenizer=tokenizer,
    )

    deepspeed_cfg = cfg.get("deepspeed", None)

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.get("epochs", 3),
        per_device_train_batch_size=cfg.get("micro_batch", 2),
        gradient_accumulation_steps=cfg.get("grad_accum", 8),
        learning_rate=cfg.get("lr", 2e-4),
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_steps=cfg.get("warmup", 100),
        bf16=True,
        max_seq_length=max_seq_len,
        packing=True,
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=cfg.get("save_total_limit", 3),
        eval_strategy=cfg.get("eval_strategy", "no"),
        eval_steps=cfg.get("eval_steps", 500),
        report_to=cfg.get("report_to", "wandb"),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        deepspeed=deepspeed_cfg,
        seed=cfg.get("seed", 42),
        dataset_text_field=cfg.get("dataset_text_field", "text"),
    )

    eval_prompts = []
    if eval_ds is not None:
        n = min(4, len(eval_ds))
        col = "prompt" if "prompt" in eval_ds.column_names else eval_ds.column_names[0]
        eval_prompts = [eval_ds[i][col] for i in range(n)]

    callbacks = [
        WandbMetricsCallback(),
        GenerationCallback(
            tokenizer=tokenizer,
            eval_prompts=eval_prompts,
            num_samples=4,
            max_new_tokens=cfg.get("gen_max_new_tokens", 256),
        ),
    ]

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
    )

    try:
        _sanity_check_masking(train_ds, collator, tokenizer)
    except Exception as e:
        print(f"[warn] masking sanity check failed: {e}")

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
