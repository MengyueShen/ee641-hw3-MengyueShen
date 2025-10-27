"""
Attention mechanisms implementation.

STUDENT IMPLEMENTATION REQUIRED:
- scaled_dot_product_attention()
- MultiHeadAttention class

This is the core of the assignment - implement attention from scratch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================================
# TODO: STUDENT IMPLEMENTATION - Scaled Dot-Product Attention
# ============================================================================
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, V)

    return output, attention_weights

# ============================================================================
# TODO: STUDENT IMPLEMENTATION - Multi-Head Attention
# ============================================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性映射层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出层
        self.W_o = nn.Linear(d_model, d_model)

    # ------------------------------
    def split_heads(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        x = x.transpose(1, 2)   # [batch, num_heads, seq_len, d_k]
        return x

    def combine_heads(self, x):
        batch_size, num_heads, seq_len, d_k = x.size()
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return x

    # ------------------------------
    def forward(self, query, key, value, mask=None):
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

       
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

       
        attn_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)

        attn_output = self.combine_heads(attn_output)


        output = self.W_o(attn_output)

        return output, attention_weights


def create_padding_mask(seq, pad_idx=0):
    """
    Create padding mask for a sequence.

    Args:
        seq: Sequence tensor [batch, seq_len]
        pad_idx: Padding token index

    Returns:
        Mask tensor [batch, 1, 1, seq_len] where 0 = padding, 1 = real token
    """
    # Create mask: 1 for real tokens, 0 for padding
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask


def create_causal_mask(seq_len, device=None):
    """
    Create causal (look-ahead) mask for decoder self-attention.

    Prevents position i from attending to positions j > i.
    This ensures the decoder can only look at previous positions.

    Args:
        seq_len: Sequence length
        device: Device to create mask on

    Returns:
        Mask tensor [1, 1, seq_len, seq_len] where 0 = masked, 1 = allowed

    Example for seq_len=4:
        [[1, 0, 0, 0],
         [1, 1, 0, 0],
         [1, 1, 1, 0],
         [1, 1, 1, 1]]
    """
    # Create lower triangular matrix (1s below and on diagonal, 0s above)
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    # Add batch and head dimensions
    return mask.unsqueeze(0).unsqueeze(0)


# ============================================================================
# Test code (for development and debugging)
# ============================================================================

if __name__ == '__main__':
    print("Testing attention implementation...")
    print("=" * 60)

    # Test 1: Scaled dot-product attention
    print("\n1. Testing scaled_dot_product_attention:")
    print("-" * 60)
    batch_size, seq_len, d_k = 2, 4, 8
    Q = torch.randn(batch_size, seq_len, d_k)
    K = torch.randn(batch_size, seq_len, d_k)
    V = torch.randn(batch_size, seq_len, d_k)

    try:
        output, weights = scaled_dot_product_attention(Q, K, V)
        print(f"✓ Input shape: {Q.shape}")
        print(f"✓ Output shape: {output.shape}")
        print(f"✓ Attention weights shape: {weights.shape}")
        print(f"✓ Weights sum to 1.0: {weights.sum(dim=-1)[0, 0]:.4f}")
        assert output.shape == Q.shape, "Output shape mismatch"
        assert weights.shape == (batch_size, seq_len, seq_len), "Weights shape mismatch"
    except NotImplementedError:
        print("✗ Not yet implemented")

    # Test 2: Attention with causal mask
    print("\n2. Testing with causal mask:")
    print("-" * 60)
    try:
        mask = create_causal_mask(seq_len)
        output, weights = scaled_dot_product_attention(Q, K, V, mask)
        print(f"✓ Masked attention weights shape: {weights.shape}")
        print(f"✓ First sequence attention pattern (should be lower triangular):")
        print(weights[0].detach().numpy().round(3))

        # Verify causal property: upper triangle should be zero
        upper_triangle = weights[0].triu(diagonal=1)
        assert upper_triangle.sum() < 1e-6, "Causal mask not working - found attention to future"
        print("✓ Causal masking working correctly")
    except NotImplementedError:
        print("✗ Not yet implemented")

    # Test 3: Multi-head attention
    print("\n3. Testing MultiHeadAttention:")
    print("-" * 60)
    d_model, num_heads = 128, 4
    try:
        mha = MultiHeadAttention(d_model, num_heads)

        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)

        output, weights = mha(query, key, value)
        print(f"✓ Input shape: {query.shape}")
        print(f"✓ Output shape: {output.shape}")
        print(f"✓ Attention weights shape: {weights.shape}")
        print(f"✓ Number of parameters: {sum(p.numel() for p in mha.parameters()):,}")

        assert output.shape == query.shape, "Output shape mismatch"
        assert weights.shape == (batch_size, num_heads, seq_len, seq_len), "Weights shape mismatch"
    except NotImplementedError:
        print("✗ Not yet implemented")

    # Test 4: Self-attention (Q=K=V)
    print("\n4. Testing self-attention (Q=K=V):")
    print("-" * 60)
    try:
        x = torch.randn(batch_size, seq_len, d_model)
        output, weights = mha(x, x, x)
        print(f"✓ Input shape: {x.shape}")
        print(f"✓ Output shape: {output.shape}")
        assert output.shape == x.shape, "Self-attention output shape mismatch"
    except NotImplementedError:
        print("✗ Not yet implemented")

    print("\n" + "=" * 60)
    print("Testing complete!")
    print("=" * 60)
