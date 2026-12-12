#!/usr/bin/env python3
"""
SECOND-SEED REPLICATE (seed 123) — robustness check requested in review.
The LoRA initialization and the data-shuffle (training order) use seed 123,
while the 150k train/val SPLIT is held identical to the seed-42 run
(split_seed = 42). So the ONLY thing that changes vs the main run is the
init + shuffle draw — isolating exactly that source of variance.

SFT: Qwen2.5-1.5B-Instruct on MetaMathQA — NEUTRAL (plain Q/A) template.

Reference-matched run for the NEUTRAL template (byte-for-byte match of the Alpaca
and ChatML runs except the prompt template). Neutral is a minimal plain-text Q/A
format. Under it the base does not fail by low accuracy (greedy 0.58, as reported
in the paper's Table 1) but by NON-TERMINATION: it rambles past its answer (heavy
truncation), a generic failure that any fine-tuning repairs. Training on this third
template helps test whether cross-template transfer is governed by structural
(plain-text) similarity or by the base's failure mode at the target template.

Matched footprint (identical to the Alpaca / ChatML runs):
    stop at global_step = 7500  (StopAtStep; scheduler on the full 9375 horizon)
    packing = False, eff. batch 16 -> 120,000 examples seen
    warmup_steps = 100, cosine, lr 2e-4, r16/alpha8/rsLoRA/dropout0.05, 7 targets
ONLY the template differs.

Environment (Kaggle):
    pip install "unsloth[kaggle-new] @ git+https://github.com/unslothai/unsloth.git"
    pip install --no-deps trl peft accelerate bitsandbytes datasets
"""

import os
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json, random
import numpy as np
import torch

from unsloth import FastLanguageModel          # must import before transformers
import transformers
from transformers import TrainerCallback
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from huggingface_hub import login

random.seed(123); np.random.seed(123); torch.manual_seed(123)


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
# CONFIG  — identical to the Alpaca / ChatML runs except OUTPUT_DIR + template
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
    seed                = 123,  # LoRA init + dataloader shuffle
    split_seed          = 42,   # data split/selection kept identical to the seed-42 run

    output_dir          = "/kaggle/working/qwen1b5_metamath_neutral_seed123",   # NEW — separate dir
    per_device_batch    = 2,
    grad_accum          = 8,           # effective batch 16
    learning_rate       = 2e-4,
    warmup_steps        = 100,
    lr_scheduler_type   = "cosine",
    weight_decay        = 0.01,
    max_grad_norm       = 1.0,
    num_train_epochs    = 1,           # -> 9375-step cosine horizon (schedule match)
    stop_at_step        = 7500,        # halt exactly where the other runs stopped

    fp16                = True,
    bf16                = False,
    save_steps          = 500,
    eval_steps          = 500,
    save_total_limit    = 2,
    use_gradient_checkpointing = "unsloth",
)

# HF push — enabled. Use a NEW repo so nothing else is overwritten.
PUSH_TO_HUB   = True
HF_REPO       = "ANONYMOUS/adapter-neutral-seed123"   # <-- change to your target repo
HF_PRIVATE    = False

os.makedirs(CFG["output_dir"], exist_ok=True)
print("Transformers:", transformers.__version__, "| CUDA:", torch.cuda.is_available())
if PUSH_TO_HUB:
    hf_login()   # fail fast if the token is missing, before the long run

# ============================================================================
# 1. Load base model + inject a FRESH LoRA (random init)
# ============================================================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = CFG["model_name"],
    max_seq_length = CFG["max_seq_len"],
    dtype          = None,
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
print("Trainable params:",
      sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, "M")

# ============================================================================
# 2. NEUTRAL formatting — the ONLY changed variable vs the other runs
# ============================================================================
# Must match the Phase-0 eval neutral "matched" cell EXACTLY: "Question: {q}\nAnswer:"
# Response is appended right after "Answer:" (no separator), same as the other runs.
NEUTRAL_TEMPLATE = "Question: {q}\nAnswer:"

def formatting_func(example):
    outputs = []
    queries   = example["query"]    if isinstance(example["query"], list)    else [example["query"]]
    responses = example["response"] if isinstance(example["response"], list) else [example["response"]]
    for q, r in zip(queries, responses):
        prompt = NEUTRAL_TEMPLATE.format(q=q.strip())
        full   = prompt + r.strip() + tokenizer.eos_token   # eos teaches termination (fixes neutral truncation)
        outputs.append(full)
    return outputs

print("\n--- sample formatted training string ---")
print(formatting_func({"query": "What is 2+2?", "response": "The answer is: 4"})[0])
print("----------------------------------------\n")

# ============================================================================
# 3. Dataset — IDENTICAL construction (same seed split, same 150k)
# ============================================================================
raw_ds    = load_dataset(CFG["dataset_name"], split="train")
val_ratio = CFG["val_size"] / len(raw_ds)
split     = raw_ds.train_test_split(test_size=val_ratio, seed=CFG["split_seed"], shuffle=True)
train_raw = split["train"].select(range(CFG["train_select"]))
val_raw   = split["test"]
print(f"Train: {len(train_raw):,} | Val: {len(val_raw):,}")

# ============================================================================
# 4. Stop-at-step callback — cosine on the 9375 horizon, halt at 7500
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
        seed                          = CFG["seed"],          # MATCH: same shuffle -> same 120k examples
        report_to                     = "none",
        remove_unused_columns         = False,
        push_to_hub                   = PUSH_TO_HUB,
        hub_model_id                  = HF_REPO if PUSH_TO_HUB else None,
        hub_private_repo              = HF_PRIVATE,
        hub_strategy                  = "checkpoint",
    ),
    callbacks = [StopAtStep(CFG["stop_at_step"])],
)

# ============================================================================
# 6. Train + save/push adapter
# ============================================================================
train_out = trainer.train()
print("\nTrainOutput:", train_out)

adapter_dir = os.path.join(CFG["output_dir"], "lora_adapter")
os.makedirs(adapter_dir, exist_ok=True)
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print("Neutral-trained LoRA adapter saved to:", adapter_dir)
if PUSH_TO_HUB:
    model.push_to_hub(HF_REPO, private=HF_PRIVATE)
    tokenizer.push_to_hub(HF_REPO, private=HF_PRIVATE)
    print("Pushed final adapter to:", f"https://huggingface.co/{HF_REPO}")

# ============================================================================
# 7. Quick inference sanity (neutral prompt)
# ============================================================================
FastLanguageModel.for_inference(model)
for q in ["What is the sum of the first 10 natural numbers?",
          "If a train travels 60 km/h for 2.5 hours, how far does it travel?"]:
    prompt = NEUTRAL_TEMPLATE.format(q=q)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=300, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id, use_cache=True)
    print(f"\nQ: {q}\nA: {tokenizer.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)}")

print("\nDone. Expected: stopped at step 7500, LR@7500 ~= 1.95e-5, eval_loss ~ 0.18.")
