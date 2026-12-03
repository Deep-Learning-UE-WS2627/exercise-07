import bz2
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
#
file1 = "Data/test.ft.txt.bz2"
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

# Testing whether the file exists and has been read properly, returning the labels and text.
# The object being passes needs to be a filepath
def test_output(file):
    file_test = Path(file)
    print(file_test.exists()) # Test if file exists
    res_t = get_labels_and_texts(file)
    print(res_t)

# Vectorizer
# TODO: Turn Steps below into function for easier use.
def vectorize_text(file, n=12000):
    vectorizer = CountVectorizer()
    vectorizer = CountVectorizer(max_features=1000, lowercase=True)
    labels, texts = get_labels_and_texts(file)
    # separate fit and transform methods!!! fit_transform does both in one step
    # X = vectorizer.fit_transform(texts)
    X = vectorizer.fit(texts)
    X1 = vectorizer.transform(texts)
    res = vectorizer.get_feature_names_out()



# Learn Vocab from Trainingfile only
# texts_vec = vectorizer.transform(file1)
# texts_vec2 = vectorizer.transform(file2)

