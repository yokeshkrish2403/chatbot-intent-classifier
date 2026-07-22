"""
A small feedforward neural network for chatbot intent classification.

Architecture:
    input (bag-of-words, size = vocab) -> Linear -> ReLU -> Linear -> logits (size = num_intents)

This is intentionally simple: the goal is a correct, explainable PyTorch
model you can describe end-to-end in an interview, not state-of-the-art
accuracy.
"""

import torch
import torch.nn as nn


class IntentClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_intents: int, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_intents),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, vocab_size) float tensor -> returns (batch_size, num_intents) logits
        return self.net(x)
