# prepare_data.py - FIXED VERSION
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
import os

def is_valid_commit(msg, diff_text):
    if not msg or not diff_text:
        return False
    words = len(msg.split())
    if words < 3 or words > 50:
        return False
    if msg.lower().startswith('merge'):
        return False
    auto_patterns = ['bump version', 'update changelog', 'revert "', 'auto-commit']
    if any(msg.lower().startswith(p) for p in auto_patterns):
        return False
    if len(diff_text) < 80 or len(diff_text) > 2500:
        return False
    added   = sum(1 for l in diff_text.splitlines() if l.startswith('+') and not l.startswith('+++'))
    removed = sum(1 for l in diff_text.splitlines() if l.startswith('-') and not l.startswith('---'))
    if added + removed < 2:
        return False
    return True

print("Starting streaming download and filtering...")
dataset = load_dataset("JetBrains-Research/commit-chronicle", split="train", streaming=True)

valid_commits = []
TARGET_COUNT  = 10000
scanned_count = 0

with tqdm(total=TARGET_COUNT, desc="Good Commits Found") as pbar:
    for item in dataset:
        scanned_count += 1
        if scanned_count % 10000 == 0:
            print(f"\n[Heartbeat] Scanned {scanned_count} | Found {len(valid_commits)} so far...")

        # mods is a LIST of dicts — extract diff text from inside each one
        mods = item.get('mods', [])
        if not isinstance(mods, list) or len(mods) == 0:
            continue

        # Language filter — check file paths inside mods
        has_python = any(
            (mod.get('new_path') or '').endswith('.py') or
            (mod.get('old_path') or '').endswith('.py')
            for mod in mods if isinstance(mod, dict)
        )
        if not has_python:
            continue

        # Build a single diff string from all mods
        diff_text = '\n'.join(
            mod.get('diff', '')
            for mod in mods if isinstance(mod, dict)
        ).strip()

        msg = item.get('message', '').strip()

        if is_valid_commit(msg, diff_text):
            valid_commits.append({
                "repo":    item.get("repo", "unknown"),
                "hash":    item.get("hash", "unknown"),
                "diff":    diff_text[:2500],
                "message": msg
            })
            pbar.update(1)

        if len(valid_commits) >= TARGET_COUNT:
            break

print(f"\nDone. Scanned {scanned_count} total commits to find {len(valid_commits)} valid ones.")

# ── Split by repo (prevents data leakage) ──
df           = pd.DataFrame(valid_commits)
unique_repos = df['repo'].unique()
train_cut    = int(len(unique_repos) * 0.8)
val_cut      = int(len(unique_repos) * 0.9)

train_repos = set(unique_repos[:train_cut])
val_repos   = set(unique_repos[train_cut:val_cut])

df['split'] = df['repo'].apply(
    lambda r: 'train' if r in train_repos else ('val' if r in val_repos else 'test')
)

os.makedirs("data", exist_ok=True)
df[df['split'] == 'train'].to_json("data/train_commits.jsonl", orient="records", lines=True)
df[df['split'] == 'val'  ].to_json("data/val_commits.jsonl",   orient="records", lines=True)
df[df['split'] == 'test' ].to_json("data/test_commits.jsonl",  orient="records", lines=True)

train_n = len(df[df['split'] == 'train'])
val_n   = len(df[df['split'] == 'val'])
test_n  = len(df[df['split'] == 'test'])

print(f"\nSaved to data/")
print(f"  Train : {train_n}")
print(f"  Val   : {val_n}")
print(f"  Test  : {test_n}")

if val_n < 50 or test_n < 50:
    print("\nWARNING: A split is too small. Re-run with TARGET_COUNT = 15000")
else:
    print("\nAll good. Upload the data/ folder to Kaggle as a dataset.")