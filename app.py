import gradio as gr
import torch
import sqlite3
import pandas as pd
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- 1. INITIALIZE SQLITE DATABASE ---
print("Initializing SQLite Database...")
conn = sqlite3.connect('commits_audit.db', check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''
    CREATE TABLE IF NOT EXISTS generated_commits (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        diff TEXT,
        generated_message TEXT,
        model_used TEXT
    )
''')
conn.commit()

# --- 2. LOAD AI MODEL ---
print("Loading Base Model & Tokenizer (4-bit)...")
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_DIR = "./cmg-qlora-final"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto"
)

print("Attaching your custom LoRA Adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
print("Model Ready!")

# --- 3. GENERATION & LOGGING LOGIC ---
def generate_commit(diff_text):
    if not diff_text.strip():
        return "Please enter a valid git diff."
        
    prompt = f"### Instruction:\nGenerate a concise commit message for this git diff.\n\n### Git Diff:\n{diff_text}\n\n### Commit Message:\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    
    outputs = model.generate(**inputs, max_new_tokens=50, temperature=0.2)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    final_message = response.split("### Commit Message:\n")[-1].strip()
    
    # Insert the result into the SQLite Database
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT INTO generated_commits (timestamp, diff, generated_message, model_used)
        VALUES (?, ?, ?, ?)
    ''', (timestamp, diff_text, final_message, "Fine-Tuned 1.5B QLoRA"))
    conn.commit()
    
    return final_message

def fetch_logs():
    # Fetch the latest 10 generations to display in the UI
    df = pd.read_sql_query("SELECT id, timestamp, generated_message, model_used FROM generated_commits ORDER BY id DESC LIMIT 10", conn)
    return df

# --- 4. BUILD THE UI ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 GenAI Commit Message Generator (Pre-Commit Hook Prototype)")
    gr.Markdown("Powered by locally fine-tuned Qwen 1.5B with embedded SQLite Audit Logging.")
    
    with gr.Tabs():
        with gr.TabItem("Generator"):
            with gr.Row():
                with gr.Column():
                    diff_input = gr.Textbox(lines=10, label="Paste your Git Diff here:")
                    submit_btn = gr.Button("Generate Commit Message", variant="primary")
                with gr.Column():
                    output_msg = gr.Textbox(lines=4, label="Generated Commit Message:", interactive=False)
            
            submit_btn.click(fn=generate_commit, inputs=diff_input, outputs=output_msg)
            
        with gr.TabItem("Database Audit Log (SQLite)"):
            gr.Markdown("### 🗄️ Real-time Generation Database")
            gr.Markdown("This table directly queries the `commits_audit.db` SQLite file to track real-world application usage.")
            log_table = gr.Dataframe(headers=["ID", "Timestamp", "Generated Message", "Model Used"], interactive=False)
            refresh_btn = gr.Button("Refresh Database View")
            
            # Load logs when clicking the refresh button
            refresh_btn.click(fn=fetch_logs, inputs=None, outputs=log_table)

if __name__ == "__main__":
    demo.launch(inbrowser=True)