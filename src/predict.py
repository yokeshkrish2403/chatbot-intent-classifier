"""
Load the trained model and classify a new sentence's intent.

Usage:
    python -m src.predict "can you check on my order"
"""

import sys

import torch

from src.data import vectorize, IDX_TO_INTENT
from src.model import IntentClassifier


def load_model(path: str = "intent_classifier.pt"):
    checkpoint = torch.load(path, weights_only=False)
    vocab = checkpoint["vocab"]
    model = IntentClassifier(vocab_size=len(vocab), num_intents=len(IDX_TO_INTENT))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab


def predict(text: str, model, vocab) -> str:
    vector = vectorize(text, vocab)
    x = torch.tensor([vector], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    predicted_idx = logits.argmax(dim=1).item()
    return IDX_TO_INTENT[predicted_idx]


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "hi there"
    model, vocab = load_model()
    intent = predict(text, model, vocab)
    print(f"Input: {text!r}")
    print(f"Predicted intent: {intent}")
