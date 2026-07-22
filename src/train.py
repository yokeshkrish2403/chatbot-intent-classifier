"""
Train the intent classifier on the toy dataset and save the trained weights.

Usage:
    python -m src.train
"""

import torch
import torch.nn as nn
import torch.optim as optim

from src.data import build_dataset, IDX_TO_INTENT
from src.model import IntentClassifier


def train(epochs: int = 200, lr: float = 0.05, seed: int = 42):
    torch.manual_seed(seed)

    X, y, vocab = build_dataset()
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    model = IntentClassifier(vocab_size=len(vocab), num_intents=len(IDX_TO_INTENT))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if epoch % 50 == 0 or epoch == epochs - 1:
            preds = logits.argmax(dim=1)
            accuracy = (preds == y_tensor).float().mean().item()
            print(f"epoch {epoch:4d} | loss {loss.item():.4f} | train accuracy {accuracy:.2%}")

    return model, vocab, losses


if __name__ == "__main__":
    trained_model, vocab, losses = train()
    torch.save(
        {"model_state": trained_model.state_dict(), "vocab": vocab},
        "intent_classifier.pt",
    )
    print("\nSaved trained model to intent_classifier.pt")
