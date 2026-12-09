import bz2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.regularizers import l2

def get_labels_and_texts(file, n=12000):
    labels = []
    texts = []
    i = 0

    for line in bz2.BZ2File(file):
        x = line.decode("utf-8")
        labels.append(int(x[9]) - 1)
        texts.append(x[10:].strip())
        i = i + 1

        if i >= n:
            return np.array(labels), texts

    return np.array(labels), texts

y_train, train_texts = get_labels_and_texts(
    "data/train.ft.txt.bz2"
)

y_test, test_texts = get_labels_and_texts(
    "data/test.ft.txt.bz2"
)

print("Training texts:", len(train_texts))
print("Test texts:", len(test_texts))

vectorizer = CountVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

X_train = X_train.toarray().astype("float32")
X_test = X_test.toarray().astype("float32")

print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)

model_normal = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model_normal.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_normal = model_normal.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

model_l2 = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation="relu",
          kernel_regularizer=l2(0.001)),
    Dense(32, activation="relu",
          kernel_regularizer=l2(0.001)),
    Dense(1, activation="sigmoid")
])

model_l2.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_l2 = model_l2.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

model_dropout = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model_dropout.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_dropout = model_dropout.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

loss_normal, acc_normal = model_normal.evaluate(
    X_test, y_test
)

loss_l2, acc_l2 = model_l2.evaluate(
    X_test, y_test
)

loss_dropout, acc_dropout = model_dropout.evaluate(
    X_test, y_test
)

print("\nTest results:")
print("Normal model:", round(acc_normal * 100, 2), "%")
print("L2 model:", round(acc_l2 * 100, 2), "%")
print("Dropout model:", round(acc_dropout * 100, 2), "%")

plt.plot(history_normal.history["accuracy"],
         label="Normal")

plt.plot(history_l2.history["accuracy"],
         label="L2")

plt.plot(history_dropout.history["accuracy"],
         label="Dropout")

plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.plot(history_normal.history["val_accuracy"],
         label="Normal")

plt.plot(history_l2.history["val_accuracy"],
         label="L2")

plt.plot(history_dropout.history["val_accuracy"],
         label="Dropout")

plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()