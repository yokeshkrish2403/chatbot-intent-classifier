# Chatbot Intent Classifier

A small PyTorch project that classifies the *intent* behind a chat message
(e.g., `"can you check on my order"` → `check_status`). Intent classification
is a core building block of conversational AI / chatbot systems: before a
chatbot can respond usefully, it needs to know what the user is asking for.

This project is intentionally small — it's meant to demonstrate a real,
working ML pipeline end-to-end (data → model → training → tests → CI), not
to be production-grade.

## What it does

1. **Data** (`src/data.py`) — a small labeled dataset of example messages
   across 5 intents: `greeting`, `farewell`, `book_appointment`,
   `check_status`, `complaint`. Text is tokenized and converted into
   bag-of-words vectors.
2. **Model** (`src/model.py`) — a feedforward neural network
   (`Linear → ReLU → Linear`) built with `torch.nn`.
3. **Training** (`src/train.py`) — trains the model with `CrossEntropyLoss`
   and the Adam optimizer, then saves the weights.
4. **Inference** (`src/predict.py`) — loads the saved model and classifies a
   new sentence.
5. **Tests** (`tests/test_model.py`) — `pytest` tests that check the
   tokenizer, the model's output shape, and that training actually reduces
   loss and reaches reasonable accuracy.
6. **CI** (`.github/workflows/ci.yml`) — a GitHub Actions pipeline that
   installs dependencies and runs the full test suite on every push and
   pull request to `main`.

## Running it locally

```bash
pip install -r requirements.txt

# Train the model
python -m src.train

# Classify a new message
python -m src.predict "i'd like to book a slot for next week"

# Run the test suite (same thing CI runs)
pytest -v
```

## Why this project

Built to apply and demonstrate, hands-on:
- Writing and training a neural network in **PyTorch**
- Core **ML fundamentals**: train/test loop, loss functions, optimizers,
  evaluating accuracy
- **Git** for version control
- **CI/CD basics** via GitHub Actions — every push is automatically tested
- A task (intent classification) directly relevant to **conversational AI /
  chatbot** systems

## Possible extensions

- Swap the bag-of-words vectorizer for pretrained embeddings
- Add a confidence threshold and a `fallback` intent for low-confidence predictions
- Wrap `predict.py` in a small REST API (e.g., FastAPI) so a chat frontend
  can call it directly
