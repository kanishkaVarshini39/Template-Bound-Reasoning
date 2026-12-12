#!/usr/bin/env python3
"""
SFT: Qwen2.5-1.5B-Instruct on MetaMathQA — NATIVE ChatML template.

This is the symmetric control for the template-invariance study. It is a
byte-for-byte match of the earlier ALPACA run EXCEPT the prompt template:
same data (same seed split, same 150k select), same LoRA config, same
optimizer, same LR schedule horizon, same number of examples seen.

Matched footprint of the Alpaca adapter (ANONYMOUS/adapter-alpaca):
    global_step   = 7500  (of 9375; epoch 0.80)
    packing       = False
    eff. batch    = 16  (per_device 2 x grad_accum 8)  -> 120,000 examples seen
    warmup_steps  = 100  (peak LR 2e-4 at step 101)
    scheduler     = cosine computed over the FULL 9375-step horizon
                    (LR at step 7500 ~= 1.95e-5, NOT ~0)  <-- preserved via StopAtStep

ONLY the template differs (Alpaca -> ChatML). Everything else is pinned.

Environment (Kaggle, as used for the Alpaca run):
    pip install "unsloth[kaggle-new] @ git+https://github.com/unslothai/unsloth.git"
    pip install --no-deps trl peft accelerate bitsandbytes datasets
    # working versions: trl==0.24.0, transformers~=5.5.0, unsloth-2026.6.1
"""

import os
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json, random
import numpy as np
import torch

# Unsloth MUST be imported before transformers.
from unsloth import FastLanguageModel
import transformers
from transformers import TrainerCallback
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from huggingface_hub import login

random.seed(42); np.random.seed(42); torch.manual_seed(42)


def hf_login():
    """Authenticate to the HF Hub. Reads HF_TOKEN from env var, else a Kaggle secret."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        raise RuntimeError(
            "No HF token found. Set env var HF_TOKEN=<your_token>, or on Kaggle add a "
            "secret named HF_TOKEN (Add-ons -> Secrets)."
        )
    login(token=token)
    print("Logged in to Hugging Face Hub.")
    return token

# ============================================================================
# CONFIG  — identical to the Alpaca run except OUTPUT_DIR + template
# ============================================================================
CFG = dict(
    model_name          = "Qwen/Qwen2.5-1.5B-Instruct",
    max_seq_len         = 2048,

    lora_r              = 16,
    lora_alpha          = 8,
    lora_dropout        = 0.05,
    lora_target_modules = ["q_proj","k_proj","v_proj","o_proj",
                           "gate_proj","up_proj","down_proj"],
    bias                = "none",
    use_rslora          = True,

    dataset_name        = "meta-math/MetaMathQA",
    val_size            = 2000,
    train_select        = 150000,
    seed                = 42,

    output_dir          = "/kaggle/working/qwen1b5_metamath_chatml",   # NEW — do not clobber Alpaca
    per_device_batch    = 2,
    grad_accum          = 8,           # effective batch 16
    learning_rate       = 2e-4,
    warmup_steps        = 100,
    lr_scheduler_type   = "cosine",
    weight_decay        = 0.01,
    max_grad_norm       = 1.0,
    num_train_epochs    = 1,           # -> 9375-step cosine horizon (schedule match)
    stop_at_step        = 7500,        # halt exactly where the Alpaca run stopped

    fp16                = True,
    bf16                = False,
    save_steps          = 500,
    eval_steps          = 500,
    save_total_limit    = 2,
    use_gradient_checkpointing = "unsloth",
)

# System string MUST match the Phase-0 eval ChatML "matched" cell.
CHATML_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# HF push — enabled. Use a NEW repo so the Alpaca adapter is never overwritten.
PUSH_TO_HUB   = True
HF_REPO       = "ANONYMOUS/adapter-chatml"   # <-- change to your target repo
HF_PRIVATE    = False   # set True to create the repo as private

os.makedirs(CFG["output_dir"], exist_ok=True)
print("Transformers:", transformers.__version__, "| CUDA:", torch.cuda.is_available())

# Authenticate now so a bad/missing token fails fast, before the long training run.
if PUSH_TO_HUB:
    hf_login()

# ============================================================================
# 1. Load base model + inject a FRESH LoRA (random init, not the Alpaca adapter)
# ============================================================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = CFG["model_name"],
    max_seq_length = CFG["max_seq_len"],
    dtype          = None,          # auto: fp16 on T4
    load_in_4bit   = False,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = FastLanguageModel.get_peft_model(
    model,
    r                          = CFG["lora_r"],
    target_modules             = CFG["lora_target_modules"],
    lora_alpha                 = CFG["lora_alpha"],
    lora_dropout               = CFG["lora_dropout"],
    bias                       = CFG["bias"],
    use_rslora                 = CFG["use_rslora"],
    use_gradient_checkpointing = CFG["use_gradient_checkpointing"],
    random_state               = CFG["seed"],
)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params: {trainable/1e6:.1f}M")

# ============================================================================
# 2. ChatML formatting — the ONLY changed variable vs the Alpaca run
# ============================================================================
def formatting_func(example):
    """Full-sequence loss (packing=False), same as Alpaca; only the wrapper differs."""
    outputs = []
    queries   = example["query"]    if isinstance(example["query"], list)    else [example["query"]]
    responses = example["response"] if isinstance(example["response"], list) else [example["response"]]
    for q, r in zip(queries, responses):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": CHATML_SYSTEM},
             {"role": "user",   "content": q.strip()}],
            tokenize=False, add_generation_prompt=True,   # ends at "<|im_start|>assistant\n"
        )
        full = prompt + r.strip() + tokenizer.eos_token   # eos = <|im_end|> -> closes assistant turn
        outputs.append(full)
    return outputs

print("\n--- sample formatted training string ---")
print(formatting_func({"query": "What is 2+2?", "response": "The answer is: 4"})[0])
print("----------------------------------------\n")

# ============================================================================
# 3. Dataset — IDENTICAL construction to the Alpaca run (same seed, same 150k)
# ============================================================================
raw_ds    = load_dataset(CFG["dataset_name"], split="train")
val_ratio = CFG["val_size"] / len(raw_ds)
split     = raw_ds.train_test_split(test_size=val_ratio, seed=CFG["seed"], shuffle=True)
train_raw = split["train"].select(range(CFG["train_select"]))
val_raw   = split["test"]
print(f"Train: {len(train_raw):,} | Val: {len(val_raw):,}")

# ============================================================================
# 4. Stop-at-step callback — keep cosine on the 9375 horizon, halt at 7500
# ============================================================================
class StopAtStep(TrainerCallback):
    def __init__(self, stop_step): self.stop_step = stop_step
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_step:
            control.should_training_stop = True
        return control

# ============================================================================
# 5. Trainer
# ============================================================================
trainer = SFTTrainer(
    model           = model,
    tokenizer       = tokenizer,
    train_dataset   = train_raw,
    eval_dataset    = val_raw,
    formatting_func = formatting_func,
    args = SFTConfig(
        output_dir                    = CFG["output_dir"],
        max_seq_length                = CFG["max_seq_len"],
        packing                       = False,               # MATCH
        dataset_num_proc              = 1,

        num_train_epochs              = CFG["num_train_epochs"],   # 9375 horizon
        # NO max_steps: StopAtStep halts at 7500 while scheduler stays on 9375
        per_device_train_batch_size   = CFG["per_device_batch"],
        gradient_accumulation_steps   = CFG["grad_accum"],
        learning_rate                 = CFG["learning_rate"],
        weight_decay                  = CFG["weight_decay"],
        warmup_steps                  = CFG["warmup_steps"],
        lr_scheduler_type             = CFG["lr_scheduler_type"],
        max_grad_norm                 = CFG["max_grad_norm"],

        fp16                          = CFG["fp16"],
        bf16                          = CFG["bf16"],
        optim                         = "adamw_8bit",
        gradient_checkpointing        = True,
        gradient_checkpointing_kwargs = {"use_reentrant": False},

        logging_steps                 = 1,
        logging_first_step            = True,
        save_strategy                 = "steps",
        save_steps                    = CFG["save_steps"],
        eval_strategy                 = "steps",
        eval_steps                    = CFG["eval_steps"],
        per_device_eval_batch_size    = CFG["per_device_batch"] * 2,
        save_total_limit              = CFG["save_total_limit"],
        seed                          = CFG["seed"],          # MATCH: same dataloader shuffle -> same 120k examples
        report_to                     = "none",
        remove_unused_columns         = False,
        push_to_hub                   = PUSH_TO_HUB,
        hub_model_id                  = HF_REPO if PUSH_TO_HUB else None,
        hub_private_repo              = HF_PRIVATE,
        hub_strategy                  = "checkpoint",   # pushes checkpoints during training
    ),
    callbacks = [StopAtStep(CFG["stop_at_step"])],
)

# ============================================================================
# 6. Train + save adapter
# ============================================================================
train_out = trainer.train()
print("\nTrainOutput:", train_out)

adapter_dir = os.path.join(CFG["output_dir"], "lora_adapter")
os.makedirs(adapter_dir, exist_ok=True)
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print("ChatML-trained LoRA adapter saved to:", adapter_dir)
if PUSH_TO_HUB:
    # push the FINAL adapter (+ tokenizer) to the repo root
    model.push_to_hub(HF_REPO, private=HF_PRIVATE)
    tokenizer.push_to_hub(HF_REPO, private=HF_PRIVATE)
    print("Pushed final adapter to:", f"https://huggingface.co/{HF_REPO}")

# ============================================================================
# 7. Quick inference sanity (ChatML prompt)
# ============================================================================
FastLanguageModel.for_inference(model)
for q in ["What is the sum of the first 10 natural numbers?",
          "If a train travels 60 km/h for 2.5 hours, how far does it travel?"]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": CHATML_SYSTEM}, {"role": "user", "content": q}],
        tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=300, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id, use_cache=True)
    print(f"\nQ: {q}\nA: {tokenizer.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)}")

print("\nDone. Expected: stopped at step 7500, LR@7500 ~= 1.95e-5, eval_loss ~ 0.18.")
