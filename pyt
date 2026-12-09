import bz2
#from zipfile import Path
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

test_file = "Data/test.ft.txt.bz2"
train_file = "Data/train.ft.txt.bz2"

def get_labels_and_texts(file, n=12000):
    if not Path(file).exists():
        raise FileNotFoundError(f"Datei nicht da: {file}")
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

def test_output(train_path, test_path, n_train=12000, n_test=3000, max_features=1000):
    train_labels, train_texts = get_labels_and_texts(train_path, n=n_train)
    test_labels, test_texts = get_labels_and_texts(test_path, n=n_test)

    vectorizer = CountVectorizer(max_features=max_features)
    train_vectors = vectorizer.fit_transform(train_texts)
    test_vectors = vectorizer.transform(test_texts)

    return train_vectors, train_labels, test_vectors, test_labels, vectorizer

X_train, y_train, X_test, y_test, vec = test_output(
    train_path=train_file,
    test_path=test_file,
    n_train=12000,
    n_test=3000,
    max_features=1000
)

print("X_train :", X_train.shape)
print("X_test :", X_test.shape)