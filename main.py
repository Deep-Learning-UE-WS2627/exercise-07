from readInTexts import get_labels_and_texts
from sklearn.feature_extraction.text import CountVectorizer
import torch
import torch.nn as nn
import torch.optim as optim


## Step 4
# Convert the text in the files on a bag of words representation.
y_train, X_train_texts = get_labels_and_texts("data/train.ft.txt.bz2")
y_test, X_test_texts = get_labels_and_texts("data/test.ft.txt.bz2")

# Establish the vocabulary on the training data only.
vectorizer = CountVectorizer()
vectorizer.fit(X_train_texts)

# Apply the vectorization to both training and test.
X_train = vectorizer.transform(X_train_texts)
X_test = vectorizer.transform(X_test_texts)

## Step 5.1
# Design and train a neural network with two hidden layers.
X_train_tensor = torch.tensor(X_train.toarray(), dtype=torch.float32)
X_test_tensor = torch.tensor(X_test.toarray(), dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

## Step 5.2
# Create variant 1 of the neural network with L2 regularization.
class NNL2(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


# Model
model_l2 = NNL2(X_train.shape[1])

# Loss
criterion = nn.CrossEntropyLoss()

# SGD with L2 regularization
optimizer_l2 = optim.SGD(
    model_l2.parameters(),
    lr=0.01,
    weight_decay=0.001
)

# Step 5.3
# Create variant 2 of the neural network with dropout regularization.
class NNDropout(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


# Model
model_dropout = NNDropout(X_train.shape[1])

# Loss
criterion = nn.CrossEntropyLoss()

# SGD without weight decay
optimizer_dropout = optim.SGD(
    model_dropout.parameters(),
    lr=0.01
)

## Step 5.4
# Training

def train_model(model, optimizer, epochs=10):

    history = {
        "train_accuracy": [],
        "test_accuracy": [],
        "train_loss": []
    }

    for epoch in range(epochs):

        # Training
        model.train()

        optimizer.zero_grad()

        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)

        loss.backward()
        optimizer.step()

        # Training Accuracy
        model.eval()

        with torch.no_grad():

            train_predictions = model(X_train_tensor).argmax(dim=1)
            train_accuracy = (
                train_predictions == y_train_tensor
            ).float().mean().item()

            # Test Accuracy
            test_predictions = model(X_test_tensor).argmax(dim=1)
            test_accuracy = (
                test_predictions == y_test_tensor
            ).float().mean().item()

        history["train_accuracy"].append(train_accuracy)
        history["test_accuracy"].append(test_accuracy)
        history["train_loss"].append(loss.item())

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {loss.item():.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f}"
        )

    return history

# Train L2 model
history_l2 = train_model(
    model_l2,
    optimizer_l2,
    epochs=10
)

print("\nTraining Dropout Model")

# Train Dropout model
history_dropout = train_model(
    model_dropout,
    optimizer_dropout,
    epochs=10
)

## Results

print("Performance Comparison")

print("L2 Regularization:")
print("Final Training Accuracy:",
      history_l2["train_accuracy"][-1])
print("Final Test Accuracy:",
      history_l2["test_accuracy"][-1])

print("\nDropout:")
print("Final Training Accuracy:",
      history_dropout["train_accuracy"][-1])
print("Final Test Accuracy:",
      history_dropout["test_accuracy"][-1])