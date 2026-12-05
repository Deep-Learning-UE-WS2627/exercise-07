"""Exercise 7: sentiment classification with bag-of-words and PyTorch."""
import argparse
import bz2
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 42


def get_labels_and_texts(file, n=12000):
    """Read the first n reviews directly from the compressed fastText file."""
    labels, texts = [], []
    with bz2.open(file, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            label, text = line.rstrip("\n").split(" ", 1)
            labels.append(int(label.removeprefix("__label__")) - 1)
            texts.append(text)
    return np.array(labels, dtype=np.int64), texts


def make_model(input_size, hidden, dropout=0.0):
    """Two hidden layers; output is one logit for each of the two classes."""
    return nn.Sequential(
        nn.Linear(input_size, hidden[0]),
        nn.ReLU(),
        nn.Dropout(dropout) if dropout else nn.Identity(),
        nn.Linear(hidden[0], hidden[1]),
        nn.ReLU(),
        nn.Dropout(dropout) if dropout else nn.Identity(),
        nn.Linear(hidden[1], 2),
    )


def batches(x, y, indices, batch_size):
    # Keep the bag-of-words matrix sparse; densify just one mini-batch.
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        yield torch.from_numpy(x[idx].toarray()), torch.from_numpy(y[idx])


@torch.no_grad()
def evaluate(model, x, y, batch_size):
    model.eval()  # disables dropout during evaluation
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    for xb, yb in batches(x, y, np.arange(len(y)), batch_size):
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return total_loss / len(y), correct / len(y)


def train_model(name, hidden, x_train, y_train, x_val, y_val, args,
                weight_decay=0.0, dropout=0.0):
    # Identical seeds, data and mini-batch order for a fair comparison.
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = make_model(x_train.shape[1], hidden, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001,
                                 weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in batches(x_train, y_train, rng.permutation(len(y_train)),
                              args.batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        train_loss, train_acc = evaluate(model, x_train, y_train, args.batch_size)
        val_loss, val_acc = evaluate(model, x_val, y_val, args.batch_size)
        history.append(dict(model=name, epoch=epoch, train_loss=train_loss,
                            train_accuracy=train_acc, val_loss=val_loss,
                            val_accuracy=val_acc))
        print(f"{name:18s} epoch {epoch:2d}: train={train_acc:.4f}, "
              f"val={val_acc:.4f}", flush=True)
    return model, history


def save_results(output, history, results, tuning, settings):
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("history.csv", history), ("test_results.csv", results),
                       ("architecture_search.csv", tuning)]:
        with (output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for result in results:
        name = result["model"]
        rows = [r for r in history if r["model"] == name]
        epochs = [r["epoch"] for r in rows]
        for ax, metric in zip(axes, ["accuracy", "loss"]):
            line, = ax.plot(epochs, [r["train_" + metric] for r in rows],
                            label=name + " (train)")
            ax.plot(epochs, [r["val_" + metric] for r in rows], "--",
                    color=line.get_color(), label=name + " (validation)")
            ax.set(xlabel="Epoch", ylabel=metric.capitalize(),
                   title=metric.capitalize() + " during training")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-train", type=int, default=12000)
    parser.add_argument("--n-test", type=int, default=12000)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)

    y, texts = get_labels_and_texts(args.data_dir / "train.ft.txt.bz2", args.n_train)
    y_test, texts_test = get_labels_and_texts(args.data_dir / "test.ft.txt.bz2",
                                             args.n_test)
    train_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                         stratify=y, random_state=SEED)
    # Learn vocabulary ONLY from training reviews, not validation or test.
    vectorizer = CountVectorizer(max_features=args.max_features, dtype=np.float32)
    x_train = vectorizer.fit_transform([texts[i] for i in train_idx])
    x_val = vectorizer.transform([texts[i] for i in val_idx])
    x_test = vectorizer.transform(texts_test)
    y_train, y_val = y[train_idx], y[val_idx]

    # Try two hidden-layer sizes. Select by validation accuracy, not test.
    candidates = []
    for hidden in [(64, 32), (128, 64)]:
        name = f"baseline_{hidden[0]}_{hidden[1]}"
        model, history = train_model(name, hidden, x_train, y_train,
                                     x_val, y_val, args)
        candidates.append((hidden, model, history))
    chosen = max(candidates, key=lambda c: c[2][-1]["val_accuracy"])
    hidden, baseline, baseline_history = chosen
    tuning = [dict(hidden_1=h[0], hidden_2=h[1],
                   final_val_accuracy=hist[-1]["val_accuracy"],
                   selected=h == hidden) for h, _, hist in candidates]
    history = [dict(r, model="baseline") for r in baseline_history]
    models = [("baseline", baseline)]
    for name, decay, dropout in [("L2", 0.001, 0.0), ("dropout", 0.0, 0.5)]:
        model, hist = train_model(name, hidden, x_train, y_train, x_val, y_val,
                                  args, weight_decay=decay, dropout=dropout)
        models.append((name, model))
        history.extend(hist)

    # Evaluate the final epoch on the held-out test data, after all training.
    results = []
    for name, model in models:
        test_loss, test_acc = evaluate(model, x_test, y_test, args.batch_size)
        last = [r for r in history if r["model"] == name][-1]
        results.append(dict(model=name, train_accuracy=last["train_accuracy"],
                            val_accuracy=last["val_accuracy"], test_accuracy=test_acc,
                            test_loss=test_loss,
                            train_test_gap=last["train_accuracy"] - test_acc))
        print(results[-1], flush=True)

    settings = dict(seed=SEED, n_train=len(y_train), n_validation=len(y_val),
                    n_test=len(y_test), vocabulary_size=x_train.shape[1],
                    hidden_layers=list(hidden), epochs=args.epochs,
                    batch_size=args.batch_size, learning_rate=0.001,
                    l2_weight_decay=0.001, dropout=0.5,
                    torch_version=str(torch.__version__))
    save_results(args.output_dir, history, results, tuning, settings)


if __name__ == "__main__":
    main()
