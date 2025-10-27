"""
Positional encoding implementations.

STUDENT IMPLEMENTATION COMPLETED:
- SinusoidalPositionalEncoding - Fixed trigonometric encoding
- LearnedPositionalEncoding - Trainable position embeddings
- NoPositionalEncoding - Baseline without position information
"""

import torch
import torch.nn as nn
import math


# ============================================================================
# Sinusoidal Positional Encoding
# ============================================================================

class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from 'Attention is All You Need'.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model

        # Create positional encoding matrix [max_len, d_model]
        pe = torch.zeros(max_len, d_model)

        # Create position indices [max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Compute division term for frequency
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Apply sine to even indices; cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension and register as buffer
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        Args:
            x: Input tensor [batch, seq_len, d_model]
        Returns:
            x + positional encoding [batch, seq_len, d_model]
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


# ============================================================================
# Learned Positional Encoding
# ============================================================================

class LearnedPositionalEncoding(nn.Module):
    """
    Learned absolute positional embeddings.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # Create learnable position embeddings
        self.position_embeddings = nn.Embedding(max_len, d_model)

        # Initialize with normal distribution
        nn.init.normal_(self.position_embeddings.weight, mean=0, std=0.02)

    def forward(self, x):
        """
        Add learned positional embeddings to input.
        """
        batch_size, seq_len, d_model = x.size()
        assert seq_len <= self.max_len, \
            f"Sequence length {seq_len} exceeds max_len {self.max_len}"

        # Create position indices [seq_len]
        positions = torch.arange(seq_len, device=x.device)

        # Get position embeddings [seq_len, d_model]
        pos_embeddings = self.position_embeddings(positions)

        # Add to input (broadcast over batch dimension)
        return x + pos_embeddings.unsqueeze(0)


# ============================================================================
# No Positional Encoding (Baseline)
# ============================================================================

class NoPositionalEncoding(nn.Module):
    """
    Baseline: No positional encoding.
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model

    def forward(self, x):
        return x


# ============================================================================
# Utility factory function
# ============================================================================

def get_positional_encoding(encoding_type, d_model, max_len=5000):
    if encoding_type == 'sinusoidal':
        return SinusoidalPositionalEncoding(d_model, max_len)
    elif encoding_type == 'learned':
        return LearnedPositionalEncoding(d_model, max_len)
    elif encoding_type == 'none':
        return NoPositionalEncoding(d_model, max_len)
    else:
        raise ValueError(f"Unknown encoding type: {encoding_type}")


# ============================================================================
# Self-test
# ============================================================================

if __name__ == '__main__':
    print("Testing positional encoding implementations...")
    print("=" * 60)

    batch_size, seq_len, d_model = 2, 16, 64
    x = torch.randn(batch_size, seq_len, d_model)

    print(f"Input shape: {x.shape}")

    # Test sinusoidal
    sin_pe = SinusoidalPositionalEncoding(d_model)
    x_sin = sin_pe(x)
    print("\n✓ Sinusoidal OK", x_sin.shape)

    # Test learned
    learned_pe = LearnedPositionalEncoding(d_model, max_len=100)
    x_learned = learned_pe(x)
    print("✓ Learned OK", x_learned.shape)

    # Test none
    no_pe = NoPositionalEncoding(d_model)
    x_no = no_pe(x)
    print("✓ None OK", x_no.shape)

    print("\nAll tests passed!")
