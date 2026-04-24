# 🚀 AI-Powered Git Pre-Commit Hook 

**An efficient, locally-hosted LLM fine-tuned for Commit Message Generation (CMG) on edge hardware.**

## 📖 Overview
Writing semantic, descriptive commit messages is a cognitive burden, often resulting in vague git histories (e.g., "fixed bug"). While massive Large Language Models (LLMs) can solve this, routing proprietary source code through cloud APIs raises severe privacy concerns. 

This project demonstrates the viability of domain-specific LLM fine-tuning on consumer-grade edge hardware. By utilizing **Quantized Low-Rank Adaptation (QLoRA)**, we successfully fine-tuned a 1.5 Billion parameter code model (`Qwen2.5-Coder-1.5B`) on an NVIDIA RTX 3050 (4GB VRAM) to automatically generate standard-compliant commit messages directly from raw git diffs.

## ✨ Key Features
* **Exploratory Data Analysis (EDA):** Uses TF-IDF and K-Means clustering to mathematically prove the dataset contains distinct architectural intents (Refactors, Fixes, Features).
* **Hardware-Constrained Fine-Tuning:** Employs 4-bit Quantization (NF4) and LoRA adapters to train a 1.5B model in under 10 hours locally.
* **Rigorous Baseline Evaluation:** Evaluates the fine-tuned model against a Zero-Shot 1.5B model and a Zero-Shot 7B model using BLEU, ROUGE, and BERTScore metrics.
* **Embedded SQLite UI:** Features a local Gradio Web App that simulates a pre-commit hook, complete with an embedded SQLite database for generation auditing.

## 🗂️ Project Structure
* `data/` - Contains the parsed JSONL training and validation datasets.
* `clustering_eda.py` - Runs K-Means clustering & PCA to visualize dataset intents.
* `train_local.py` - The QLoRA 4-bit fine-tuning script.
* `plot_metrics.py` - Extracts training logs to plot the loss curve graph.
* `eval_baselines.py` - Evaluates the models and calculates BLEU/ROUGE/BERTScore.
* `app.py` - The Gradio Web UI with SQLite audit logging.

## 🚀 How to Run

### 1. Prerequisites
Ensure you have Python 3.10+ installed and your virtual environment activated.
```bash
pip install torch transformers peft accelerate bitsandbytes evaluate rouge-score bert-score scikit-learn matplotlib gradio pandas

### Environment Setup
To perfectly replicate the environment and avoid dependency conflicts, use the provided Conda environment file:

```bash
conda env create -f environment.yml
conda activate genai_final