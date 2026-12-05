# Exercise 7 – Solution

## Run the experiment

Python 3.10+ is recommended. Copy the solution files into the original
`exercise-07` repository, keeping the existing compressed data files:

```
data/train.ft.txt.bz2
data/test.ft.txt.bz2
```

Install the dependencies and run the experiment from the repository root:

```bash
python -m pip install -r requirements.txt
python exercise07.py
```

The program reads the first 12,000 reviews from each compressed file without
extracting the full text to disk. To use different sample sizes, use
`--n-train` and `--n-test`. Use `python exercise07.py --help` for more options.

## Step 4 – Representing text

The labels are converted from 1/2 to 0/1 (negative/positive).
The training sample is split into 80% training and 20% validation, stratified
by label. `CountVectorizer` learns a vocabulary of at most 5,000 words from
the training partition only. The validation and test reviews are transformed
using the same vocabulary. The resulting matrices contain word counts and
remain sparse until a mini-batch is passed to the neural network.

## Step 5 – Regularization

Two feed-forward architectures (64/32 and 128/64 hidden units) are tried.
Each has two ReLU hidden layers and two output logits. Cross-entropy loss
and Adam (learning rate 0.001) are used. The architecture with the higher
final validation accuracy is selected for the controlled comparison:

- Baseline: no explicit regularization.
- L2: Adam with weight_decay=0.001 (coupled L2 penalty).
- Dropout: probability 0.5 after both hidden-layer activations.

All variants use the same split, seed (42), batch size (128) and 10 epochs.
Accuracy and unpenalized cross-entropy are measured in evaluation mode on
the training and validation partitions after every epoch. The independent
test sample is used only for the final comparison.

## Step 6 – Commit and push

Run the following in your original Git repository. Replace `UZKACCOUNT`
with your own university account name. If that branch already exists,
switch to it with `git checkout UZKACCOUNT` instead.

```bash
git checkout -b UZKACCOUNT
git add .gitignore exercise07.py requirements.txt SOLUTION.md results/
git commit -m "Solve exercise 7: bag of words and regularization"
git push -u origin UZKACCOUNT
```

The data directory is ignored so the compressed files are not included
in the commit. The branch and push must be performed with your account.

## Measured results

The following values were obtained from the supplied data (seed 42;
9,600 training, 2,400 validation and 12,000 test reviews).

| Model | Train accuracy | Validation accuracy | Test accuracy | Test loss | Train–test gap |
|---|---:|---:|---:|---:|---:|
| baseline | 100.00% | 85.17% | 84.62% | 0.9725 | 15.38 pp |
| L2 | 99.72% | 84.75% | 84.14% | 0.6374 | 15.58 pp |
| dropout | 99.98% | 85.38% | 85.14% | 0.6463 | 14.84 pp |

The 128/64 baseline was selected because its final validation accuracy
(85.17%) exceeded that of the 64/32 architecture (83.96%).

The baseline reaches 100% training accuracy while its validation accuracy
decreases from 86.67% in epoch 1 to 85.17% in epoch 10, indicating overfitting.
Dropout gives the highest final test accuracy (85.14%) and the smallest
train–test gap, but overfitting remains. L2 reduces test cross-entropy
substantially compared to the baseline, but does not improve test accuracy
for the chosen penalty. Dropout also reduces test cross-entropy.
The accuracy difference between dropout and baseline is only 0.53 percentage
points; these are single-seed results, not evidence of statistical significance.
Earlier stopping or stronger tuning could be explored in future experiments.

See `results/learning_curves.png` for the training and validation curves,
`results/history.csv` for per-epoch measurements,
`results/architecture_search.csv` for architecture selection, and
`results/test_results.csv` for the final comparison.
`results/settings.json` records the experiment configuration.
