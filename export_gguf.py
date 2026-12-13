# -*- coding: utf-8 -*-
import os
# снимаем offline на уровне Python (важно: не ставить =1!)
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.pop(k, None)

from unsloth import FastLanguageModel

# грузим ПАПКУ АДАПТЕРА — unsloth сам подтянет базу и сольёт (без load_adapter!)
model, tokenizer = FastLanguageModel.from_pretrained(
    "lora_adapter", max_seq_length=4096, load_in_4bit=True)

model.save_pretrained_gguf(
    "qwen25-phleb", tokenizer, quantization_method="q4_k_m")
print("GGUF READY")