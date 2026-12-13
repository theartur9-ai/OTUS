# -*- coding: utf-8 -*-
# train.py — QLoRA-адаптер «флеболог» (unsloth 2026.12.8 / TRL 1.20 / transformers 5.18)
import inspect, pathlib, json
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

MAX_LEN = 4096
MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL, max_seq_length=MAX_LEN, load_in_4bit=True, dtype=None)

model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)

ds = load_dataset("json", data_files="data/train.jsonl", split="train")

def render(ex):
    msgs = ex["messages"]
    if any(m.get("tool_calls") or m.get("role") == "tool" for m in msgs):
        text = "\n".join(
            f"{m['role']}: {m.get('content','') or json.dumps(m.get('tool_calls'), ensure_ascii=False)}"
            for m in msgs)
        return {"text": text}
    try:
        return {"text": tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False)}
    except Exception:
        return {"text": None}

ds = ds.map(render)
ds = ds.filter(lambda e: e["text"] is not None)
ds = ds.train_test_split(test_size=0.05, seed=42)

len_kw = "max_length" if "max_length" in inspect.signature(SFTConfig).parameters else "max_seq_length"
cfg = dict(per_device_train_batch_size=2, gradient_accumulation_steps=8,
           num_train_epochs=2, learning_rate=2e-4, lr_scheduler_type="cosine",
           warmup_ratio=0.05, optim="adamw_8bit", bf16=True,
           logging_steps=2, eval_strategy="steps", eval_steps=10,
           save_strategy="epoch", output_dir="outputs",
           report_to="none", seed=42)
cfg[len_kw] = MAX_LEN
cfg["packing"] = False 

trainer = SFTTrainer(
    model=model,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    processing_class=tokenizer,          # ← КЛЮЧЕВОЕ: без него tokenizer=None в unsloth-zoo
    args=SFTConfig(**cfg))
trainer.train()
model.save_pretrained("lora_adapter")
tokenizer.save_pretrained("lora_adapter")
print("DONE:", pathlib.Path("lora_adapter").exists())