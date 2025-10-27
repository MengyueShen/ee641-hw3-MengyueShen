"""
analyze.py

EE 641 - Homework 3 (Problem 2) : Positional Encoding and Length Extrapolation
-----------------------------------------------------------------------------

This script does Part E:
- Load the trained models (sinusoidal / learned / none)
- Evaluate extrapolation to longer sequence lengths (32, 64, 128, 256)
- Save quantitative results as JSON
- Plot extrapolation accuracy curves
- Visualize learned positional embeddings

Output files (will be created under results/extrapolation/):
    extrapolation_results.json
    extrapolation_curves.png
    learned_position_embeddings.png
"""

import os
import json
import torch
import matplotlib.pyplot as plt
from src.model import create_model


# ============================================================
# Config for analysis
# ============================================================

ENCODINGS = ["sinusoidal", "learned", "none"]
SEQ_LENGTHS = [32, 64, 128, 256]
RESULT_DIR = "results/extrapolation"

# pick device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# Synthetic data generation for extrapolation evaluation
# ============================================================

def generate_synthetic_batch(seq_len, batch_size=128, vocab_size=100):
    """
    Generate a batch of sequences for the "is this strictly increasing?" task.

    Each sample:
      - X: 1D tensor of length seq_len, values in [0, vocab_size-1]
      - y: scalar label
          1 if sequence is strictly increasing
          0 otherwise

    We generate half positive (strictly increasing), half negative (not strictly).
    """
    half = batch_size // 2

    # --- positive (strictly increasing) examples ---
    pos_list = []
    for _ in range(half):
        # create a strictly increasing sequence
        # do this by sampling random positive steps and then cumulative summing
        steps = torch.randint(low=1, high=4, size=(seq_len,), dtype=torch.long)
        start = torch.randint(low=0, high=max(1, vocab_size // 3), size=(1,), dtype=torch.long)
        seq = torch.cumsum(torch.cat([start, steps[:-1]]), dim=0)
        seq = torch.clamp(seq, max=vocab_size - 1)
        pos_list.append(seq)
    pos_batch = torch.stack(pos_list, dim=0)  # [half, seq_len]
    pos_labels = torch.ones(half, dtype=torch.long)  # label 1

    # --- negative (NOT strictly increasing) examples ---
    neg_list = []
    for _ in range(batch_size - half):
        seq = torch.randint(low=0, high=vocab_size, size=(seq_len,), dtype=torch.long)
        # Ensure it's NOT strictly increasing. If it accidentally is, swap two nearby elements.
        # strictly increasing means seq[i] < seq[i+1] for all i
        while torch.all(seq[:-1] < seq[1:]):
            i = torch.randint(0, seq_len - 1, size=(1,))
            j = i + 1
            tmp = seq[i].clone()
            seq[i] = seq[j]
            seq[j] = tmp
        neg_list.append(seq)
    neg_batch = torch.stack(neg_list, dim=0)  # [batch_size-half, seq_len]
    neg_labels = torch.zeros(batch_size - half, dtype=torch.long)  # label 0

    # concat positives and negatives
    X = torch.cat([pos_batch, neg_batch], dim=0)      # [batch_size, seq_len]
    y = torch.cat([pos_labels, neg_labels], dim=0)    # [batch_size]

    # shuffle inside this batch
    idx = torch.randperm(batch_size)
    X = X[idx]
    y = y[idx]

    return X, y


def generate_synthetic_loader(seq_len, total_samples=2048, batch_size=128, vocab_size=100):
    """
    Make a list of (X,y) mini-batches for evaluation.
    Not a real torch.utils.data.DataLoader, but iterable the same way in eval.

    total_samples is approximate (rounded up to full batches).
    """
    batches = []
    num_batches = (total_samples + batch_size - 1) // batch_size
    for _ in range(num_batches):
        X, y = generate_synthetic_batch(
            seq_len=seq_len,
            batch_size=batch_size,
            vocab_size=vocab_size
        )
        batches.append((X, y))
    return batches  # list of (X, y)


# ============================================================
# Evaluation helpers
# ============================================================

def evaluate_model(model, loader_like):
    """
    Compute accuracy of 'model' on the synthetic evaluation loader.
    loader_like is a list of (X,y) from generate_synthetic_loader.
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in loader_like:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(X)                # shape [B, num_classes], usually [B,2]
            preds = torch.argmax(logits, -1) # shape [B]

            correct += (preds == y).sum().item()
            total += y.numel()

    return correct / total if total > 0 else 0.0


def load_trained_model(encoding_type):
    """
    Load the best checkpoint for a given positional encoding type.
    Rebuild the exact same model architecture using the saved config.

    We assume train.py saved checkpoints like:
        results/<encoding_type>/best_model.pth
    and that checkpoint is a dict with keys:
        'model_state_dict', 'config', 'encoding_type', ...
    """
    ckpt_path = os.path.join("results", encoding_type, "best_model.pth")
    if not os.path.exists(ckpt_path):
        return None, None

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    config = ckpt["config"]

    # Rebuild exact model architecture
    model = create_model(
        encoding_type=encoding_type,
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        max_seq_len=config["max_seq_len"],
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, config


# ============================================================
# Plotting
# ============================================================

def plot_extrapolation_curves(results_dict):
    """
    Draw accuracy vs sequence length (log-scale x-axis),
    one curve per encoding type.
    """
    plt.figure(figsize=(8, 6))

    for encoding_type, acc_table in results_dict.items():
        lengths = sorted(acc_table.keys())           # e.g. [32,64,128,256]
        accs = [acc_table[L] for L in lengths]       # [acc_at_32, acc_at_64, ...]
        plt.plot(lengths, accs, marker="o", label=encoding_type)

    plt.xscale("log", base=2)
    plt.xlabel("Sequence Length")
    plt.ylabel("Accuracy")
    plt.title("Extrapolation Accuracy vs Sequence Length")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(RESULT_DIR, "extrapolation_curves.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f" Saved plot to {out_path}")
    plt.close()


# ============================================================
# Learned positional embedding visualization
# ============================================================

def visualize_learned_embeddings():
    """
    For the learned positional encoding model:
    - grab its learned position embedding matrix
    - save a heatmap to learned_position_embeddings.png
    """
    encoding_type = "learned"
    ckpt_path = os.path.join("results", encoding_type, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print("⚠️  Skipping learned embedding visualization (no learned model found)")
        return

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    config = ckpt["config"]

    model = create_model(
        encoding_type=encoding_type,
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        max_seq_len=config["max_seq_len"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Try common attribute names for learned positional embeddings
    if hasattr(model.pos_encoding, "position_embeddings"):
        pos_emb = model.pos_encoding.position_embeddings.weight.detach().cpu().numpy()
    elif hasattr(model.pos_encoding, "weight"):
        pos_emb = model.pos_encoding.weight.detach().cpu().numpy()
    else:
        print("⚠️  Could not locate learned positional embedding weights on model.pos_encoding")
        return

    plt.figure(figsize=(10, 4))
    plt.imshow(pos_emb, aspect="auto", cmap="viridis")
    plt.colorbar(label="Embedding value")
    plt.title("Learned Positional Embeddings")
    plt.xlabel("Embedding dimension")
    plt.ylabel("Position index")

    out_path = os.path.join(RESULT_DIR, "learned_position_embeddings.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"🎨 Saved learned embedding visualization to {out_path}")
    plt.close()


# ============================================================
# Driver
# ============================================================

def run_extrapolation_analysis():
    print(f"\nRunning extrapolation analysis on {str(DEVICE).upper()}...\n")

    all_results = {}  # {encoding_type: {seq_len: acc, ...}, ...}

    for encoding_type in ENCODINGS:
        print(f"=== Encoding: {encoding_type.upper()} ===")

        model, config = load_trained_model(encoding_type)
        if model is None:
            print(f"⚠️  Skipping {encoding_type}: checkpoint not found.")
            continue

        per_length_results = {}

        for seq_len in SEQ_LENGTHS:
            print(f"→ Testing sequence length {seq_len}")

            # Build synthetic evaluation "loader"
            eval_batches = generate_synthetic_loader(
                seq_len=seq_len,
                total_samples=2048,
                batch_size=128,
                vocab_size=config["vocab_size"]
            )

            acc = evaluate_model(model, eval_batches)
            per_length_results[seq_len] = acc
            print(f"   Accuracy = {acc:.4f}")

        all_results[encoding_type] = per_length_results

    # Save numeric results
    out_json = os.path.join(RESULT_DIR, "extrapolation_results.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=4)
    print(f"\n Saved JSON results to {out_json}")

    # Plot accuracy curves
    plot_extrapolation_curves(all_results)

    # Visualize learned position embeddings
    visualize_learned_embeddings()


if __name__ == "__main__":
    run_extrapolation_analysis()
    print("\n✓ All extrapolation analyses completed successfully.")
