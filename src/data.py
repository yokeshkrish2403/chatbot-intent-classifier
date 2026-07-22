"""
Toy training data + bag-of-words vectorizer for a chatbot intent classifier.

In a production chat system, this step is normally replaced by a proper
tokenizer/embedding layer (e.g., a pretrained transformer). A bag-of-words
representation is used here to keep the example small, dependency-light,
and fast enough to train on a laptop in seconds.
"""

import re

# A handful of labeled examples per intent. Small on purpose — this is a
# learning project, not a production dataset.
TRAINING_DATA = [
    ("hi there", "greeting"),
    ("hello", "greeting"),
    ("good morning", "greeting"),
    ("hey, how are you", "greeting"),
    ("bye", "farewell"),
    ("goodbye", "farewell"),
    ("see you later", "farewell"),
    ("talk to you soon", "farewell"),
    ("i want to book an appointment", "book_appointment"),
    ("can i schedule a visit", "book_appointment"),
    ("book me a slot for tomorrow", "book_appointment"),
    ("i need to set up an appointment", "book_appointment"),
    ("what is the status of my order", "check_status"),
    ("where is my package", "check_status"),
    ("can you check my order status", "check_status"),
    ("has my request been processed", "check_status"),
    ("this is not working", "complaint"),
    ("i am unhappy with the service", "complaint"),
    ("i want to file a complaint", "complaint"),
    ("this is frustrating, nothing is fixed", "complaint"),
]

INTENTS = sorted({label for _, label in TRAINING_DATA})
INTENT_TO_IDX = {intent: idx for idx, intent in enumerate(INTENTS)}
IDX_TO_INTENT = {idx: intent for intent, idx in INTENT_TO_IDX.items()}


def tokenize(text: str):
    """Lowercase and split on non-alphanumeric characters."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(texts):
    vocab = {}
    for text in texts:
        for token in tokenize(text):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def vectorize(text: str, vocab: dict):
    """Convert a sentence into a bag-of-words vector (list[int])."""
    vector = [0] * len(vocab)
    for token in tokenize(text):
        if token in vocab:
            vector[vocab[token]] += 1
    return vector


def build_dataset():
    """Return (X, y, vocab) where X is a list of vectors and y is a list of int labels."""
    texts = [t for t, _ in TRAINING_DATA]
    labels = [label for _, label in TRAINING_DATA]

    vocab = build_vocab(texts)
    X = [vectorize(t, vocab) for t in texts]
    y = [INTENT_TO_IDX[label] for label in labels]

    return X, y, vocab
