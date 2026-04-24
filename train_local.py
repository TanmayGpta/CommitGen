# --- WINDOWS ENCODING FIX (MUST BE AT THE VERY TOP) ---
import os
import sys
os.environ["PYTHONUTF8"] = "1"
# ------------------------------------------------------

import torch
import time
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig

print("Loading local datasets...")
DATA_DIR = "./data" 
train_data = load_dataset('json', data_files=f'{DATA_DIR}/train_commits.jsonl', split='train')
val_data   = load_dataset('json', data_files=f'{DATA_DIR}/val_commits.jsonl', split='train')

print("Setting up 1.5B Model for 4GB VRAM...")
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Aggressive 4-bit quantization to save memory
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA specifically the way Claude suggested to avoid memory leaks
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

def formatting_prompts_func(example):
    # No more loops! Just format the single row directly into a string.
    text = (
        f"### Instruction:\n"
        f"Generate a concise commit message for this git diff.\n\n"
        f"### Git Diff:\n{example['diff']}\n\n"
        f"### Commit Message:\n{example['message']}"
        f"{tokenizer.eos_token}"
    )
    return text

# STRICT VRAM LIMITS APPLIED HERE (max_seq_length removed per Claude)
training_args = SFTConfig(
    output_dir="./cmg-qlora-output",
    max_length=512,              # Placed here exactly as Claude suggested
    num_train_epochs=3,
    per_device_train_batch_size=1,      # MUST be 1 for 4GB VRAM
    gradient_accumulation_steps=16,     # Effective batch = 16
    warmup_steps=50,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    load_best_model_at_end=True,
    report_to="none",
    gradient_checkpointing=True         # CRITICAL for RTX 3050 survival
)

# Claude's Terminal UI Monitor
class VerboseCallback(TrainerCallback):
    def __init__(self):
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        print(f"\n{'='*50}")
        print(f"TRAINING STARTED")
        print(f"Total steps      : {state.max_steps}")
        print(f"Epochs           : {args.num_train_epochs}")
        print(f"Effective batch  : {args.per_device_train_batch_size * args.gradient_accumulation_steps}")
        print(f"{'='*50}\n")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0 and state.global_step > 0:
            elapsed  = time.time() - self.start_time
            progress = state.global_step / state.max_steps
            eta_mins = ((elapsed / progress) * (1 - progress)) / 60 if progress > 0 else 0
            loss     = state.log_history[-1].get('loss', 'N/A') if state.log_history else 'N/A'
            loss_str = f"{loss:.4f}" if isinstance(loss, float) else loss
            print(
                f"Step {state.global_step:>4}/{state.max_steps} | "
                f"Loss: {loss_str} | "
                f"Progress: {progress*100:.1f}% | "
                f"ETA: {eta_mins:.1f} min"
            )

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            val_loss = metrics.get('eval_loss', 'N/A')
            val_str  = f"{val_loss:.4f}" if isinstance(val_loss, float) else val_loss
            print(f"\n── Eval at step {state.global_step} | Val Loss: {val_str} ──\n")

    def on_train_end(self, args, state, control, **kwargs):
        total_mins = (time.time() - self.start_time) / 60
        print(f"\n{'='*50}")
        print(f"TRAINING COMPLETE — {total_mins:.1f} minutes total")
        if state.log_history:
            final_loss = state.log_history[-1].get('loss', 'N/A')
            loss_str   = f"{final_loss:.4f}" if isinstance(final_loss, float) else final_loss
            print(f"Final loss : {loss_str}")
        print(f"{'='*50}\n")

trainer = SFTTrainer(
    model=model,
    train_dataset=train_data,
    eval_dataset=val_data,
    args=training_args,
    formatting_func=formatting_prompts_func,
    
    callbacks=[VerboseCallback()]
)

print("Starting local training... Do not open other heavy apps!")
trainer.train()
# trainer.train(resume_from_checkpoint=True)

trainer.save_model("./cmg-qlora-final")
print("Training complete! Adapter saved to ./cmg-qlora-final")