import json
import matplotlib.pyplot as plt

# 1. Load the saved training history
state_path = "./cmg-qlora-output/checkpoint-1620/trainer_state.json"

try:
    with open(state_path, "r") as f:
        data = json.load(f)
except FileNotFoundError:
    print(f"Could not find {state_path}. Checking the checkpoint folders instead...")
    # If it's not in the final folder, it will be in your last checkpoint
    state_path = "./cmg-qlora-output/checkpoint-1600/trainer_state.json"
    with open(state_path, "r") as f:
        data = json.load(f)

# 2. Extract the numbers
steps = []
train_loss = []
eval_steps = []
eval_loss = []

for log in data["log_history"]:
    if "loss" in log:
        steps.append(log["step"])
        train_loss.append(log["loss"])
    if "eval_loss" in log:
        eval_steps.append(log["step"])
        eval_loss.append(log["eval_loss"])

# 3. Draw the Graph
plt.figure(figsize=(10, 6))
plt.plot(steps, train_loss, label="Training Loss", color="blue", alpha=0.6)
plt.plot(eval_steps, eval_loss, label="Validation Loss", color="red", marker="o", linewidth=2)

# Make it look professional for your academic report
plt.title("Qwen 1.5B Fine-Tuning: Loss Curve over 3 Epochs", fontsize=14)
plt.xlabel("Training Steps", fontsize=12)
plt.ylabel("Loss (Cross-Entropy)", fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)

# 4. Save the image
plt.savefig("loss_curve_report.png", dpi=300, bbox_inches="tight")
print("Success! Open 'loss_curve_report.png' to see your graph.")