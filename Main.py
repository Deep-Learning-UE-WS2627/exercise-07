import bz2
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
#
file1 = "test.ft.txt.bz2"
file2 = "train.ft.txt.bz2"

# Optimalerweise Output in Variable speichern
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

# Vectorizer
vectorizer = CountVectorizer(max_features=1000, lowercase=True)
# separate fit and transform methods!!! fit_transform does both in one step
#X = vectorizer.fit_transform(get_labels_and_texts(file))
# Learn Vocab from Trainingfile only
vectorizer.fit(file1)
texts_vec = vectorizer.transform(file1)
texts_vec2 = vectorizer.transform(file2)

