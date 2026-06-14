import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

from training.reward_normalization import normalize_reward_model


SYSTEM_PROMPT = (
    "You are a news summarization assistant. "
    "Generate concise, factually accurate summaries."
)


def _format_pair(tokenizer, prompt: str, response: str, max_len: int):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Summarize the following article:\n\n{prompt}"},
        {"role": "assistant", "content": response},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_len,
        padding=False,
        return_tensors=None,
    )
    return enc["input_ids"], enc["attention_mask"]


def _build_tokenize_fn(tokenizer, max_len: int):
    def _fn(example):
        ids_c, mask_c = _format_pair(tokenizer, example["prompt"], example["chosen"], max_len)
        ids_r, mask_r = _format_pair(tokenizer, example["prompt"], example["rejected"], max_len)
        return {
            "input_ids_chosen": ids_c,
            "attention_mask_chosen": mask_c,
            "input_ids_rejected": ids_r,
            "attention_mask_rejected": mask_r,
        }
    return _fn


def _init_scalar_head(model):
    # zero weights, tiny random bias so logits start near 0
    head = model.score if hasattr(model, "score") else model.classifier
    with torch.no_grad():
        for p in head.parameters():
            if p.dim() >= 2:
                p.zero_()
            else:
                p.normal_(mean=0.0, std=1e-3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct")
    pref_path = cfg["preference_dataset_path"]
    output_dir = cfg.get("output_dir", "checkpoints/reward_model")
    max_seq_len = cfg.get("max_seq_len", 2048)
    ppo_prompts_path = cfg.get("ppo_prompts_path", "data/ppo_prompts")
    sft_model_path = cfg.get("sft_model_path", "checkpoints/sft")
    norm_samples = cfg.get("norm_samples", 512)

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    _init_scalar_head(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora_cfg)

    ds = load_from_disk(pref_path)
    if "train" not in ds:
        ds = ds.train_test_split(test_size=0.05, seed=42)
    train_ds = ds["train"]
    val_ds = ds.get("test") or ds.get("validation")

    tok_fn = _build_tokenize_fn(tokenizer, max_seq_len)
    keep_cols = ["input_ids_chosen", "attention_mask_chosen",
                 "input_ids_rejected", "attention_mask_rejected"]
    train_ds = train_ds.map(tok_fn, remove_columns=train_ds.column_names)
    if val_ds is not None:
        val_ds = val_ds.map(tok_fn, remove_columns=val_ds.column_names)

    reward_cfg = RewardConfig(
        output_dir=output_dir,
        per_device_train_batch_size=cfg.get("micro_batch", 1),
        per_device_eval_batch_size=cfg.get("micro_batch", 1),
        gradient_accumulation_steps=cfg.get("grad_accum", 16),
        learning_rate=cfg.get("lr", 1e-5),
        lr_scheduler_type="cosine",
        warmup_steps=cfg.get("warmup", 50),
        num_train_epochs=cfg.get("epochs", 1),
        bf16=True,
        max_length=max_seq_len,
        logging_steps=cfg.get("logging_steps", 10),
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=cfg.get("eval_steps", 200),
        save_strategy="epoch",
        report_to=cfg.get("report_to", ["wandb"]),
        remove_unused_columns=False,
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        seed=cfg.get("seed", 42),
    )

    trainer = RewardTrainer(
        model=model,
        args=reward_cfg,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics = {}
    train_eval = trainer.evaluate(train_ds.select(range(min(2000, len(train_ds)))))
    metrics["train_acc_final"] = float(train_eval.get("eval_accuracy", float("nan")))
    if val_ds is not None:
        val_eval = trainer.evaluate(val_ds)
        metrics["val_acc_final"] = float(val_eval.get("eval_accuracy", float("nan")))
    else:
        metrics["val_acc_final"] = None

    with open(Path(output_dir) / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # release training model before vLLM spins up the SFT for sampling
    del trainer
    del model
    torch.cuda.empty_cache()

    prompts_ds = load_from_disk(ppo_prompts_path)
    if hasattr(prompts_ds, "column_names") and "prompt" in prompts_ds.column_names:
        prompt_list = prompts_ds["prompt"]
    else:
        split = list(prompts_ds.keys())[0]
        prompt_list = prompts_ds[split]["prompt"]

    normalize_reward_model(
        model_path=output_dir,
        prompts=prompt_list,
        num_samples=norm_samples,
        sft_model_path=sft_model_path,
        output_path=str(Path(output_dir) / "normalization.json"),
    )


if __name__ == "__main__":
    main()
