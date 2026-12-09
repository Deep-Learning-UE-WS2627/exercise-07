import bz2
from zipfile import Path
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

file1 = "pytb-1.0.0.train.bz2"
file2 = "pytb-1.0.0.test.bz2"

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

def test_output(file):
    file_test = Path(file)

    print(f"File: {file_test.name}")
    file_size = file_test.stat().st_size