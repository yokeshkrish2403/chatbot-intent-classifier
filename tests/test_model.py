import torch

from src.data import build_dataset, vectorize, tokenize, IDX_TO_INTENT
from src.model import IntentClassifier
from src.train import train


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hi There!") == ["hi", "there"]


def test_vectorize_length_matches_vocab():
    _, _, vocab = build_dataset()
    vector = vectorize("hello there", vocab)
    assert len(vector) == len(vocab)


def test_model_forward_output_shape():
    X, y, vocab = build_dataset()
    model = IntentClassifier(vocab_size=len(vocab), num_intents=len(IDX_TO_INTENT))
    batch = torch.tensor(X[:4], dtype=torch.float32)
    logits = model(batch)
    assert logits.shape == (4, len(IDX_TO_INTENT))


def test_training_reduces_loss():
    _, _, losses = train(epochs=200)
    # Loss at the end of training should be well below the initial loss —
    # a basic sanity check that the model is actually learning.
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.5


def test_training_reaches_reasonable_train_accuracy():
    model, vocab, _ = train(epochs=200)
    X, y, _ = build_dataset()
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    preds = model(X_tensor).argmax(dim=1)
    accuracy = (preds == y_tensor).float().mean().item()
    # Tiny toy dataset — the model should be able to fit it almost perfectly.
    assert accuracy >= 0.9
