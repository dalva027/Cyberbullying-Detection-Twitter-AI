# Cyberbullying Detection on Twitter with Machine Learning

A natural-language-processing project that classifies tweets into cyberbullying categories using classical machine-learning models and a neural network. The full pipeline — data exploration, text preprocessing, feature extraction, model comparison, hyperparameter tuning, and evaluation — is contained in a single Jupyter notebook.

> ⚠️ **Content warning:** The dataset consists of real tweets and contains offensive language, slurs, and hateful content. This material is present solely for the purpose of training models to detect and combat online abuse.

## Overview

Cyberbullying is a persistent problem on social media platforms. This project builds and compares text classifiers that automatically detect whether a tweet constitutes cyberbullying and, if so, which type. Each tweet is assigned one of six labels:

| Label | Description |
|---|---|
| `age` | Bullying targeting a person's age |
| `ethnicity` | Bullying targeting ethnicity/race |
| `gender` | Bullying targeting gender |
| `religion` | Bullying targeting religion |
| `other_cyberbullying` | Bullying that doesn't fit the above categories |
| `not_cyberbullying` | Benign tweets |

The best models (tuned Linear SVC and Logistic Regression with chi-squared feature selection) reach **~82% accuracy** across 5-fold stratified cross-validation, with especially strong performance on the `age`, `ethnicity`, and `religion` classes (F1 ≈ 0.95–0.98).

## Dataset

The project uses the [Cyberbullying Classification dataset](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) from Kaggle (`cyberbullying_tweets.csv`, ~47,000 tweets, two columns: `tweet_text` and `cyberbullying_type`).

Because the full dataset is large, the notebook works with a **random sample of 10,000 tweets** (`random_state=60` for reproducibility). The sample is nearly balanced, with roughly 1,600–1,700 tweets per class. After preprocessing, 116 duplicate tweets are dropped, leaving **9,884 tweets**.

The CSV is **not included in this repository** — download it from Kaggle and place `cyberbullying_tweets.csv` next to the notebook before running.

## Pipeline

### 1. Data exploration
- Inspect the sample, data types, and class distribution (bar chart of tweets per class).

### 2. Text preprocessing
Each tweet is passed through a cleaning pipeline built from small composable functions:

1. Lowercasing
2. Punctuation removal
3. URL removal (`http(s)://…`, `www.…`)
4. Mention removal (`@user`)
5. Hashtag removal (`#topic`)
6. Non-alphabetic character and digit removal
7. Tokenization (NLTK `word_tokenize`)
8. Stop-word removal — NLTK English stop words plus Twitter-specific noise (`rt`, `amp`, `mkr`, `brb`, `u`, `lol`)
9. Lemmatization (NLTK `WordNetLemmatizer`)
10. Stemming (NLTK `PorterStemmer`)

Duplicates created by cleaning are then removed.

### 3. Feature extraction
Three bag-of-words representations are built with scikit-learn and compared using a Decision Tree as a baseline model (70/30 train/test split, `random_state=123`):

| Representation | Vectorizer | Baseline accuracy |
|---|---|---|
| **Term Presence** (binary) | `CountVectorizer(binary=True)` | **0.807** |
| Term Frequency | `CountVectorizer()` | 0.803 |
| TF-IDF | `TfidfVectorizer(norm="l1")` | 0.803 |

Term Presence performed (marginally) best and is used for all subsequent modeling. The resulting feature matrix has ~18,800 vocabulary features.

### 4. Model comparison
Four classifiers are trained on the Term Presence features with the same 70/30 split:

| Model | Accuracy / micro-F1 |
|---|---|
| **Logistic Regression** | **0.821** |
| Linear SVC | 0.815 |
| Decision Tree | 0.805 |
| Multinomial Naive Bayes | 0.733 |

### 5. Cross-validation, feature selection & hyperparameter tuning
The two best models are re-evaluated with **5-fold stratified cross-validation**. Within each fold:

- **Feature selection:** chi-squared test on the training fold; only features with *p* < 0.05 are kept.
- **Hyperparameter tuning:** `GridSearchCV` (accuracy scoring)
  - Linear SVC — grid over `penalty` (l1/l2), `C`, and `intercept_scaling`; best: `{'C': 0.09, 'penalty': 'l2', 'intercept_scaling': 1.0}`
  - Logistic Regression — grid over `penalty` (l1/l2) and `C`; best: `{'C': 1, 'penalty': 'l2'}`

| Model (tuned, 5-fold CV) | Avg. accuracy | Avg. F1 (micro) |
|---|---|---|
| Linear SVC | **0.82** | **0.82** |
| Logistic Regression | 0.81 | 0.81 |

Per-class results are consistent across folds: `age`, `ethnicity`, and `religion` are detected with F1 ≈ 0.95–0.98 and `gender` with F1 ≈ 0.85–0.88, while `not_cyberbullying` and `other_cyberbullying` are much harder (F1 ≈ 0.55–0.60) — the models frequently confuse these two catch-all categories with each other.

### 6. Overfitting check
Logistic Regression scores ~0.90 on training data vs. ~0.81 on test data, indicating mild overfitting but reasonable generalization.

### 7. Neural network (Keras / TensorFlow)
A small feed-forward network is trained on the chi-squared-selected features as a comparison:

- Architecture: `Dense(10, relu)` → `Dense(6, sigmoid)` (~15.9k parameters)
- Loss: sparse categorical cross-entropy; Optimizer: SGD
- Training: 40 epochs, batch size 10, with a held-out validation set; labels encoded with `LabelEncoder`

| Split | Accuracy |
|---|---|
| Training | 0.882 |
| Test | **0.821** |

Training/validation accuracy and loss curves are plotted to inspect convergence and overfitting.

## Results summary

All tuned approaches converge around **81–82% accuracy** on this 6-class problem. Targeted categories (age, ethnicity, religion, gender) are highly separable from text features alone, while distinguishing `not_cyberbullying` from `other_cyberbullying` remains the main source of error.

## Getting started

### Prerequisites
- Python 3.9+
- Jupyter Notebook / JupyterLab (or Google Colab)

### Installation

```bash
pip install pandas numpy matplotlib scikit-learn nltk emoji tensorflow jupyter
```

The notebook downloads all NLTK resources on first run (`nltk.download('all')`).

### Running

1. Download `cyberbullying_tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) and place it in the repository root.
2. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook Damian_Alvarez_G_PR3.ipynb
   ```
3. Run all cells top to bottom. Note that the grid-search cross-validation cells can take several minutes.

## Project structure

```
.
├── Damian_Alvarez_G_PR3.ipynb   # Full analysis: EDA → preprocessing → features → models → evaluation
├── cyberbullying_tweets.csv     # Dataset (download from Kaggle; not committed)
└── README.md
```

## Possible improvements

- Train on the full ~47k-tweet dataset rather than a 10k sample.
- Merge or drop the ambiguous `other_cyberbullying` class (a commented-out experiment in the notebook) to reduce confusion with `not_cyberbullying`.
- Try n-gram features, word embeddings (Word2Vec/GloVe), or transformer models (e.g., BERT) for richer text representations.
- Use lemmatization *or* stemming rather than both, and evaluate the impact of each preprocessing step.
- Add a confusion matrix and error analysis for the hardest classes.

## Author

**Damian Alvarez**

## Acknowledgments

- Dataset: [Cyberbullying Classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) by Andrew Maranhão, based on the work of J. Wang, K. Fu, and C.T. Lu, *"SOSNet: A Graph Convolutional Network Approach to Fine-Grained Cyberbullying Detection"* (IEEE Big Data 2020).
