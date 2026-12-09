import bz2
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import precision_score, recall_score, f1_score


def get_labels_and_texts(file, n=12000):
    labels = []
    texts = []
    with bz2.open(file, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            labels.append(int(line[9]) - 1)
            texts.append(line[10:].strip())
    return np.array(labels), texts


test_labels, test_texts = get_labels_and_texts("data/test.ft.txt.bz2")
train_labels, train_texts = get_labels_and_texts("data/train.ft.txt.bz2")

# Vokabular nur auf den Trainingsdaten lernen
vectorizer = CountVectorizer(max_features=1000, lowercase=True)
train_vec = vectorizer.fit_transform(train_texts)
test_vec = vectorizer.transform(test_texts)
print(train_vec.shape, test_vec.shape)

# Sparse-Matrizen und Labels in Tensoren umwandeln
x_train_t = torch.tensor(train_vec.toarray(), dtype=torch.float32)
x_test_t = torch.tensor(test_vec.toarray(), dtype=torch.float32)
y_train_t = torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1)  # Form (n, 1)

train_loader = DataLoader(
    TensorDataset(x_train_t, y_train_t), batch_size=64, shuffle=True
)


def evalu(model):
    model.eval()  # Dropout o. Ä. ausschalten
    with torch.no_grad():
        # setzt voraus, dass das Modell mit Sigmoid endet
        y_pred = (model(x_test_t) > 0.5).int().numpy().ravel()
    print("precision:", precision_score(test_labels, y_pred))
    print("recall:", recall_score(test_labels, y_pred))
    print("f1:", f1_score(test_labels, y_pred))

model_1 = nn.Sequential(
    nn.Linear(1000, 10),  # 1000 Eingabe-Features statt 9
    nn.ReLU(),            # Aktivierung der versteckten Schicht
    nn.Linear(10, 10),
    nn.ReLU(),
    nn.Linear(10, 1),     # ein Ausgabewert
    nn.Sigmoid()          # Wahrscheinlichkeit zwischen 0 und 1
)

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model_1.parameters(), lr=0.001)

model_1.train()
for epoch in range(10):
    total_loss = 0
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model_1(x_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoche {epoch + 1}: Loss {total_loss / len(train_loader):.4f}")

evalu(model_1)

def make_model(hidden1=64, hidden2=32, dropout=0.0):
    return nn.Sequential(
        nn.Linear(1000, hidden1),
        nn.ReLU(),
        nn.Dropout(dropout),      # bei 0.0 wirkungslos
        nn.Linear(hidden1, hidden2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden2, 1),
        nn.Sigmoid(),
    )


def f1_on(model, x, y_true):
    model.eval()  # Dropout ausschalten
    with torch.no_grad():
        y_pred = (model(x) > 0.5).int().numpy().ravel()
    return f1_score(y_true, y_pred)


def train(model, weight_decay=0.0, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    loss_fn = nn.BCELoss()
    for epoch in range(epochs):
        model.train()  # Dropout wieder einschalten
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
        print(f"Epoche {epoch + 1}: "
              f"Train-F1 {f1_on(model, x_train_t, train_labels):.3f} | "
              f"Test-F1 {f1_on(model, x_test_t, test_labels):.3f}")
    return model


print("--- Basis ---")
base = train(make_model())

print("--- L2-Regularisierung ---")
l2 = train(make_model(), weight_decay=1e-3)

print("--- Dropout ---")
drop = train(make_model(dropout=0.5))