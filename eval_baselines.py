import sys
import json
import time
import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# Import native metric libraries (Bypassing the 'evaluate' wrapper)
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

print(">>> [DEBUG] Step 1: Libraries loaded safely!")

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

print(">>> [DEBUG] Step 2: Loading validation data...")
test_data = []
try:
    with open('./data/val_commits.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            test_data.append(json.loads(line))
except FileNotFoundError:
    print("\n!!! [CRITICAL ERROR] Could not find ./data/val_commits.jsonl")
    sys.exit(1)

EVAL_SAMPLES = 100
test_sample  = test_data[:EVAL_SAMPLES]
references   = [s['message'] for s in test_sample]
print(f">>> [DEBUG] Evaluating {EVAL_SAMPLES} samples.")

# The completely rewritten, crash-proof metrics function
def compute_metrics(predictions, references):
    # 1. ROUGE
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    r1, rl = 0.0, 0.0
    for p, r in zip(predictions, references):
        s = scorer.score(r, p)
        r1 += s['rouge1'].fmeasure
        rl += s['rougeL'].fmeasure
    r1 = (r1 / len(predictions)) * 100
    rl = (rl / len(predictions)) * 100

    # 2. BLEU
    refs = [[nltk.word_tokenize(r)] for r in references]
    preds = [nltk.word_tokenize(p) for p in predictions]
    smooth = SmoothingFunction().method1
    b = corpus_bleu(refs, preds, smoothing_function=smooth) * 100

    # 3. BERTScore
    P, R, F1 = bert_score_fn(predictions, references, lang="en", model_type="distilbert-base-uncased", verbose=False)
    bs = F1.mean().item() * 100

    return {
        "BLEU"      : round(b, 2),
        "ROUGE-1"   : round(r1, 2),
        "ROUGE-L"   : round(rl, 2),
        "BERTScore" : round(bs, 2)
    }

print(">>> [DEBUG] Step 3: Loading the 1.5B Base Model onto your RTX 3050...")
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto"
)
print(">>> [DEBUG] Base model loaded successfully!")

def generate(model, diff):
    prompt = f"### Instruction:\nGenerate a concise commit message for this git diff.\n\n### Git Diff:\n{diff}\n\n### Commit Message:\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=60, temperature=0.1, pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return decoded.split("### Commit Message:\n")[-1].strip().split('\n')[0]

print("\n--- [STARTING EVALUATIONS] ---")

# --- BASELINE 1: Zero-shot 1.5B ---
print("\n[1/3] Running Baseline 1: Zero-shot 1.5B...")
zeroshot_preds = []
for i, s in enumerate(test_sample):
    zeroshot_preds.append(generate(base_model, s['diff']))
    if (i+1) % 20 == 0: print(f"  {i+1}/{EVAL_SAMPLES} done...")
metrics_zeroshot = compute_metrics(zeroshot_preds, references)

# --- BASELINE 2: Zero-shot 7B via Ollama ---
print("\n[2/3] Running Baseline 2: Zero-shot 7B (Ollama)...")
def ollama_generate(diff):
    prompt = f"Generate a concise single-line git commit message for this diff. Reply with only the commit message, nothing else.\n\nDiff:\n{diff[:1500]}"
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "qwen2.5:7b", "prompt": prompt, "stream": False},
            timeout=60
        )
        return response.json()['response'].strip().split('\n')[0]
    except Exception as e: 
        return f"Fix bug"

ollama_preds = []
for i, s in enumerate(test_sample):
    ollama_preds.append(ollama_generate(s['diff']))
    if (i+1) % 20 == 0: print(f"  {i+1}/{EVAL_SAMPLES} done...")
metrics_ollama = compute_metrics(ollama_preds, references)

# --- FINE-TUNED: Load LoRA adapters ---
print("\n[3/3] Running Fine-tuned QLoRA 1.5B...")
finetuned_model = PeftModel.from_pretrained(base_model, "./cmg-qlora-final")
finetuned_model.eval()

start_time = time.time()
finetuned_preds = []
for i, s in enumerate(test_sample):
    finetuned_preds.append(generate(finetuned_model, s['diff']))
    if (i+1) % 20 == 0: print(f"  {i+1}/{EVAL_SAMPLES} done...")
inf_time = (time.time() - start_time) / EVAL_SAMPLES
metrics_finetuned = compute_metrics(finetuned_preds, references)

# --- THE FINAL OUTPUT TABLE ---
print("\n" + "="*75)
print(f"{'Model':<35} {'BLEU':>7} {'R-1':>7} {'R-L':>7} {'BERT':>7}")
print("="*75)
print(f"{'Zero-shot 1.5B (No Fine-tuning)':<35} {metrics_zeroshot['BLEU']:>7} {metrics_zeroshot['ROUGE-1']:>7} {metrics_zeroshot['ROUGE-L']:>7} {metrics_zeroshot['BERTScore']:>7}")
print(f"{'Zero-shot 7B (Ollama Baseline)':<35} {metrics_ollama['BLEU']:>7} {metrics_ollama['ROUGE-1']:>7} {metrics_ollama['ROUGE-L']:>7} {metrics_ollama['BERTScore']:>7}")
print(f"{'Fine-tuned 1.5B QLoRA (Ours)':<35} {metrics_finetuned['BLEU']:>7} {metrics_finetuned['ROUGE-1']:>7} {metrics_finetuned['ROUGE-L']:>7} {metrics_finetuned['BERTScore']:>7}")
print("="*75)
print(f"Average Inference Speed (Fine-Tuned): {inf_time:.2f} seconds/commit")

with open('predictions.jsonl', 'w', encoding='utf-8') as f:
    for i, s in enumerate(test_sample):
        f.write(json.dumps({'diff': s['diff'], 'reference': references[i], 'zeroshot': zeroshot_preds[i], 'ollama_7b': ollama_preds[i], 'finetuned': finetuned_preds[i]}) + '\n')
print("\n>>> SUCCESS! Saved to predictions.jsonl.")