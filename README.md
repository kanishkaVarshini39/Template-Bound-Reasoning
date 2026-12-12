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
 
