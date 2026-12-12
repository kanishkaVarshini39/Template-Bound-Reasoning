# Template-Bound Reasoning: Capability, Access, and Failure Modes in Fine-Tuned Small Language Models

Small language models are routinely fine-tuned with one prompt template and then evaluated or deployed with another.The same model can score very differently when only the template changes.The questions that matters,

     Q1. Lost or hidden? When a fine-tuned skill fails under a new template, is the capability gone, or just hidden?
     Q2. What decides transfer? Template similarity, the base model’s competence, or something else?
     Q3. Where does it happen? At which layers does template dependence appear?

## Overview

Base model: `Qwen/Qwen2.5-1.5B-Instruct`. We fine-tune three LoRA adapters that
are identical except for the prompt template used to wrap training examples
(Alpaca, ChatML, Neutral), then evaluate every model under every template on
GSM8K and analyze the internal representations.

```
train/         LoRA fine-tuning, one adapter per prompt template (matched 7,500-step recipe)
eval/          sharded evaluation grid (greedy + pass@8) with the failure taxonomy
analysis/      metric aggregation, uniform re-scoring, and cross-template CKA
second_seed/   second-seed replicates for the seed-robustness check (Findings)
```
 
## Requirements

```
pip install unsloth trl peft accelerate bitsandbytes datasets   # training
pip install vllm transformers datasets numpy torch              # evaluation
pip install transformers peft datasets numpy matplotlib torch   # CKA analysis
```

Training targets a single T4-class GPU (LoRA, fp16). Evaluation uses vLLM on the
merged adapters. Datasets (`meta-math/MetaMathQA`, `openai/gsm8k`) are pulled
from the Hugging Face Hub.

## Reproduce

### 1. Train the adapters (`train/`)
Each script trains one adapter with an identical recipe, changing only the
template. `sft_alpaca.py`, `sft_chatml.py`, and `sft_neutral.py` are provided (one per
template), identical except for the prompt template. All three stop at
`global_step = 7500` (matched footprint) via the `StopAtStep` callback.
Set a Hugging Face token (`HF_TOKEN` env var) and your own target repo in
`HF_REPO` before enabling push.

```
python train/sft_chatml.py
python train/sft_neutral.py
```

### 2. Evaluate the grid (`eval/`)
`phase0_eval_sharded.py` evaluates the base model and an adapter across a
template per GPU (set `TEMPLATE_SHARD`); point `ADAPTER_ID` at the adapter to
score. `phase0_newtargets_sharded.py` evaluates all models on three held-out
templates (novel-scaffold, bare, competent). Both write per-generation JSONL
plus a summary CSV, and reuse a frozen 500-problem subset for pass@8.

```
python eval/phase0_eval_sharded.py        # TEMPLATE_SHARD in {T_alpaca,T_chatml,T_neutral}
python eval/phase0_newtargets_sharded.py  # TARGET_SHARD  in {T_novelhard,T_bare,T_competent}
```

### 3. Analyze (`analysis/`)
- `phase0_merge.py <dir>` — aggregates the JSONL shards into the transfer matrix.
- `phase0_rescore.py <dir>` — re-scores every generation with one uniform
  last-number rule (robustness of the reported numbers to extraction).
- `phase2_cka.py <dir>` — layer-wise cross-template CKA for base + three
  adapters; produces the per-layer CKA figure.

```
python analysis/phase0_merge.py   ./results
python analysis/phase0_rescore.py ./results
python analysis/phase2_cka.py     ./results
```

### 4. Seed-robustness check (`second_seed/`)
Re-runs of the Alpaca and Neutral adapters under a second random seed (seed 123;
LoRA initialization and data-shuffle changed, the 150k train/val split held
fixed via `split_seed = 42`), used for the seed-robustness result in the paper.
`sft_alpaca_seed123.py` and `sft_neutral_seed123.py` mirror the matched recipe in
`train/`, changing only the seed. `phase0_eval_hf_greedy.py` scores the Alpaca
target with a plain Transformers greedy decoder (no vLLM); set `MODEL_TAG`,
`ADAPTER_ID`, and `TEMPLATES_TO_RUN` at the top.

```
python second_seed/sft_alpaca_seed123.py
python second_seed/sft_neutral_seed123.py
python second_seed/phase0_eval_hf_greedy.py   # greedy accuracy + leakage count
```

## Findings

1. Capability is template-invariant, and the template depen- dence lives entirely in access. 
2. Cross-template access transfer is asymmetric, and is pre- dicted by neither template similarity nor base competence.
3. What governs transfer is the base model’s failure mode at the target template. 
4. The template dependence has a representational signature in the mid-to-late layers.

