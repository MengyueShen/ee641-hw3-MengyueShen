"""
analyze.py  --  EE641 HW3  Part E
Analyze and visualize attention patterns from a trained transformer model.

Generates:
  results/attention_patterns/*.png
  results/head_analysis/head_importance.json
  results/head_analysis/head_ablation.png
"""

import os
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.model import Seq2SeqTransformer
from src.dataset import create_dataloaders
from src.attention import create_causal_mask

# -----------------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------------

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def visualize_attention_heatmaps(attn_weights, save_dir, sample_id):
    """
    attn_weights: [num_layers, num_heads, seq_len, seq_len]
    """
    ensure_dir(save_dir)
    num_layers, num_heads = attn_weights.shape[:2]

    for l in range(num_layers):
        for h in range(num_heads):
            plt.figure(figsize=(5, 4))
            plt.imshow(attn_weights[l, h], cmap="viridis")
            plt.colorbar()
            plt.title(f"Layer {l+1} Head {h+1}")
            plt.xlabel("Key positions")
            plt.ylabel("Query positions")
            plt.tight_layout()
            out_path = os.path.join(save_dir, f"sample{sample_id}_L{l+1}_H{h+1}.png")
            plt.savefig(out_path, dpi=100)
            plt.close()


def compute_accuracy(model, dataloader, device):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            mask = create_causal_mask(tgt_input.size(1), device=device)
            logits = model(src, tgt_input, tgt_mask=mask)
            preds = logits.argmax(-1)
            mask_valid = (tgt_output != 0)
            correct += ((preds == tgt_output) & mask_valid).sum().item()
            total += mask_valid.sum().item()
    return correct / total


# -----------------------------------------------------------------------------
# Hook extraction of attention weights
# -----------------------------------------------------------------------------

def register_attention_hooks(model, storage):
    """
    Attach forward hooks to capture attention weights from attention modules.
    We'll store (name, attn_tensor) pairs in a list.
    """
    def make_hook(name):
        def hook(module, input, output):
            # 假设 output[1] 是注意力权重: [B, num_heads, Q, K]
            attn = output[1].detach().cpu()
            storage.append((name, attn))
        return hook

    for name, module in model.named_modules():
        # 我们先沿用你的类型筛选逻辑：跟 encoder_layers[0].self_attn 的类相同
        if isinstance(module, type(model.encoder_layers[0].self_attn)):
            module.register_forward_hook(make_hook(name))

# -----------------------------------------------------------------------------
# Head Ablation
# -----------------------------------------------------------------------------

def head_ablation_analysis(model, val_loader, device, save_dir):
    """
    Iteratively zero out attention heads and measure accuracy drop.
    """
    ensure_dir(save_dir)
    model.eval()
    base_acc = compute_accuracy(model, val_loader, device)
    print(f"Base validation accuracy: {base_acc:.4f}")

    importance = []
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, type(model.encoder_layers[0].self_attn)):
                num_heads = module.num_heads
                for h in range(num_heads):
                    # backup weights
                    Wq, Wk, Wv = module.W_q.weight.data.clone(), module.W_k.weight.data.clone(), module.W_v.weight.data.clone()

                    # zero out one head (approx: zero slice of projection weights)
                    d_k = module.d_k
                    start, end = h * d_k, (h + 1) * d_k
                    module.W_q.weight.data[start:end, :] = 0
                    module.W_k.weight.data[start:end, :] = 0
                    module.W_v.weight.data[start:end, :] = 0

                    acc = compute_accuracy(model, val_loader, device)
                    drop = base_acc - acc
                    importance.append({"layer": name, "head": h, "drop": float(drop)})

                    # restore
                    module.W_q.weight.data.copy_(Wq)
                    module.W_k.weight.data.copy_(Wk)
                    module.W_v.weight.data.copy_(Wv)

                    print(f"Layer {name} Head {h}: acc drop {drop:.4f}")

    with open(os.path.join(save_dir, "head_importance.json"), "w") as f:
        json.dump(importance, f, indent=2)

    # plot bar chart of drop magnitudes
    drops = [x["drop"] for x in importance]
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(drops)), drops)
    plt.xlabel("Head index")
    plt.ylabel("Accuracy drop")
    plt.title("Head Ablation Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "head_ablation.png"), dpi=120)
    plt.close()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    )
    device = torch.device(device)
    print(f"Using device: {device}")

    results_dir = "results"
    model_path = os.path.join(results_dir, "best_model.pth")

    # Load checkpoint
    ckpt = torch.load(model_path, map_location=device)
    config = ckpt["config"]

    # Recreate model
    model = Seq2SeqTransformer(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_encoder_layers=config["num_encoder_layers"],
        num_decoder_layers=config["num_decoder_layers"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("✓ Loaded trained model.")

    # Load data
    train_loader, val_loader, test_loader = create_dataloaders(
        config["data_dir"], batch_size=8
    )

    # -------------------------------------------------------------------------
    # 1. Visualize attention weights on sample test batch
    # -------------------------------------------------------------------------
    print("\nExtracting attention weights...")
    attn_storage = []
    register_attention_hooks(model, attn_storage)

    # run one forward pass to trigger hooks
    src, tgt = next(iter(test_loader))
    src, tgt = src.to(device), tgt.to(device)
    tgt_input = tgt[:, :-1]
    tgt_mask = create_causal_mask(tgt_input.size(1), device=device)
    _ = model(src, tgt_input, tgt_mask=tgt_mask)

    if len(attn_storage) == 0:
        print("⚠️ No attention weights captured (check hook compatibility).")
    else:
        # attn_storage is list of tuples: (name, attn_tensor)
        # where attn_tensor shape is [B, num_heads, Q, K]

        # group by (Q, K) shape, pick the most common shape
        shape_buckets = {}
        for name, attn in attn_storage:
            shape_key = tuple(attn.shape[-2:])  # (Q, K)
            shape_buckets.setdefault(shape_key, []).append((name, attn))

        # choose the dominant shape
        dominant_shape = max(shape_buckets.keys(), key=lambda s: len(shape_buckets[s]))
        chosen_list = shape_buckets[dominant_shape]  # list of (name, attn)

        print(f"Found multiple attention shapes, using shape {dominant_shape} from {len(chosen_list)} modules.")

        # stack along "layers" dimension using only that shape
        # each attn: [B, num_heads, Q, K]
        chosen_attns = [attn for (_, attn) in chosen_list]
        attn_tensor = torch.stack(chosen_attns, dim=0)  # [num_layers_filtered, B, heads, Q, K]

        # we'll visualize batch 0
        # attn_tensor_for_plot: [num_layers_filtered, heads, Q, K]
        attn_tensor_for_plot = attn_tensor[:, 0]  # take first sample in batch

        # visualize
        visualize_attention_heatmaps(
            attn_tensor_for_plot,  # shape: [num_layers_filtered, num_heads, Q, K]
            os.path.join(results_dir, "attention_patterns"),
            sample_id=0
        )
        print("✓ Saved attention heatmaps to results/attention_patterns/")


    # -------------------------------------------------------------------------
    # 2. Head Ablation Study
    # -------------------------------------------------------------------------
    print("\nRunning head ablation analysis...")
    head_ablation_analysis(model, val_loader, device, os.path.join(results_dir, "head_analysis"))
    print("✓ Head ablation analysis complete.")

    print("\nAll analysis complete!  Results saved under:")
    print(f"  {results_dir}/attention_patterns/")
    print(f"  {results_dir}/head_analysis/")


if __name__ == "__main__":
    main()
