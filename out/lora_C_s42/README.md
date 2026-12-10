---
base_model: GroNLP/gpt2-small-italian
library_name: peft
tags: [lora, text-generation, italian]
---

# lora_C_s42

Condition C: with [CHAR] / [PROFILE] fields (system).
LoRA r=8, alpha=16, target `c_attn`; 294,912 trainable parameters (0.27%).
Trained on 449 lines (chapters 1–28), seed 42, 8 epochs, 78 s (C) / 65 s (A) on an RTX 4060.
Final validation loss: 4.676 (C) / 4.679 (A).
