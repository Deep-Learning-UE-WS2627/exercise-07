import argparse
import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
from textworks import get_labels_and_texts

class TextClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0.0):
        super().__init__()
        layers = [
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.extend(
            [
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            ]
        )
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_size, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


def accuracy(model, features, labels):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for start in range(0, features.shape[0], 256):
            batch_features = torch.from_numpy(
                features[start:start + 256].toarray()
            ).float()
            batch_labels = torch.from_numpy(
                labels[start:start + 256]
            ).long()
            predictions = model(batch_features).argmax(dim=1)
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.shape[0]

    return correct / total


def train_model(
    model,
    train_features,
    train_labels,
    validation_features,
    validation_labels,
    epochs,
    learning_rate,
    weight_decay,
):
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_function = nn.CrossEntropyLoss()
    history = []

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(train_features.shape[0]).numpy()

        for start in range(0, train_features.shape[0], 256):
            indices = permutation[start:start + 256]
            batch_features = torch.from_numpy(
                train_features[indices].toarray()
            ).float()
            batch_labels = torch.from_numpy(
                train_labels[indices]
            ).long()

            optimizer.zero_grad()
            loss = loss_function(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

        train_accuracy = accuracy(model, train_features, train_labels)
        validation_accuracy = accuracy(
            model,
            validation_features,
            validation_labels,
        )
        history.append((train_accuracy, validation_accuracy))
        print(
            f"Epoch {epoch + 1:3d}/{epochs}: "
            f"train accuracy={train_accuracy:.4f}, "
            f"validation accuracy={validation_accuracy:.4f}"
        )

    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--test-size", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    train_labels, train_texts = get_labels_and_texts(
        "data/train.ft.txt.bz2",
        args.train_size,
    )
    test_labels, test_texts = get_labels_and_texts(
        "data/test.ft.txt.bz2",
        args.test_size,
    )

    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=5000,
    )
    train_features = vectorizer.fit_transform(train_texts)
    test_features = vectorizer.transform(test_texts)

    train_features, validation_features, train_labels, validation_labels = (
        train_test_split(
            train_features,
            train_labels,
            test_size=0.1,
            random_state=42,
            stratify=train_labels,
        )
    )

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Training samples: {train_features.shape[0]}")
    print(f"Validation samples: {validation_features.shape[0]}")
    print(f"Test samples: {test_features.shape[0]}")

    variants = {
        "baseline": {"dropout": 0.0, "weight_decay": 0.0},
        "regularization": {"dropout": 0.0, "weight_decay": 0.001},
        "dropout": {"dropout": 0.4, "weight_decay": 0.0},
    }

    for name, settings in variants.items():
        print(f"\nTraining variant: {name}")
        model = TextClassifier(
            input_size=train_features.shape[1],
            hidden_size=args.hidden_size,
            dropout=settings["dropout"],
        )
        train_model(
            model,
            train_features,
            train_labels,
            validation_features,
            validation_labels,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=settings["weight_decay"],
        )

        train_accuracy = accuracy(model, train_features, train_labels)
        test_accuracy = accuracy(model, test_features, test_labels)
        print(
            f"{name}: train accuracy={train_accuracy:.4f}, "
            f"test accuracy={test_accuracy:.4f}"
        )


if __name__ == "__main__":
    main()
