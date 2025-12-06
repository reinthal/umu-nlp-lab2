# /// script
# [tool.marimo.runtime]
# auto_instantiate = false
# ///

import marimo

__generated_with = "0.18.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import pickle
    from pathlib import Path

    import marimo as mo
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.metrics import f1_score, precision_recall_curve
    from tqdm import tqdm

    count_vectorizer = CountVectorizer(min_df=2, max_df=0.95)
    count_cleaned_vectorizer = CountVectorizer(min_df=2, max_df=0.95)

    def get_count(dataset: list[str], include_bigrams: bool = False) -> int:
        if include_bigrams:
            vectorizer = CountVectorizer(ngram_range=(1, 2))
        else:
            vectorizer = CountVectorizer()
        dataset_count_vectorized = vectorizer.fit_transform(dataset)
        return dataset_count_vectorized.shape[1]

    tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_cleaned_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    # Load preprocessed datasets from disk
    data_dir = Path("./data")

    with open(data_dir / "datasets.pkl", "rb") as f:
        datasets = pickle.load(f)
    X_train = datasets["X_train"]
    y_train = datasets["y_train"]
    X_test = datasets["X_test"]
    y_test = datasets["y_test"]

    # Get number of unique categories
    num_categories = len(set(y_train) | set(y_test))

    # Display the number of samples in each set
    mo.md(f"""
    **20 Newsgroups Dataset Loaded from Disk**

    - Training samples: {len(X_train)})
    - Test samples: {len(X_test)})
    - Number of categories: {num_categories}

    **Available datasets:**
    - `X_train`, `X_test`: Original text data
    - `X_train_cleaned`, `X_test_cleaned`: Cleaned and stemmed text data
    - `y_train`, `y_test`: Labels
    """)
    return (
        datasets,
        f1_score,
        fetch_20newsgroups,
        get_count,
        json,
        num_categories,
        pickle,
        precision_recall_curve,
        tqdm,
    )


@app.cell
def _():
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize

    ps = PorterStemmer()

    stop_words = set(stopwords.words("english"))

    def clean_and_stem(doc, include_stemming: bool = True):
        tokens = word_tokenize(doc)
        new_tokens = []
        for token in tokens:
            token = token.lower()
            if token.isalpha() and token not in stop_words:
                if include_stemming:
                    stemmed = ps.stem(token)
                    new_tokens.append(stemmed)
                else:
                    new_tokens.append(token)
        return " ".join(new_tokens)

    return (clean_and_stem,)


@app.cell
def _(fetch_20newsgroups):
    newsgroups_train = fetch_20newsgroups(subset="train")
    newsgroups_test = fetch_20newsgroups(subset="test")
    print(
        "How many instances do the training and test subsets of the fetch_20newsgroups dataset contain?"
    )
    print(f"len train: {len(newsgroups_train['data'])}")
    print(f"len test: {len(newsgroups_test['data'])}")
    return (newsgroups_train,)


@app.cell
def _(newsgroups_train, num_categories):
    print(
        "How many classes are there in the dataset, and what are the names of these classes?"
    )
    print(num_categories)
    for target in newsgroups_train["target_names"]:
        print(target)
    return


@app.cell
def _(clean_and_stem, get_count, newsgroups_train):
    print(
        "How does the dimension of the count vector representation vary depending on the preprocessing approach, including:  "
    )
    print()
    print("raw texts,")
    print(get_count(newsgroups_train["data"]))
    print()

    print("preprocessed texts (excluding stemming),")
    preprocessed_no_stemming = [
        clean_and_stem(doc, include_stemming=False) for doc in newsgroups_train["data"]
    ]

    print(get_count(preprocessed_no_stemming))
    print()

    print("preprocessed texts (including stemming),")
    preprocessed_w_stemming = [
        clean_and_stem(doc, include_stemming=True) for doc in newsgroups_train["data"]
    ]

    print(get_count(preprocessed_w_stemming))
    print()

    print("preprocessed texts with bigrams. ")
    print(get_count(preprocessed_w_stemming, include_bigrams=True))
    print()
    return


@app.cell
def _(datasets):
    import copy

    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neural_network import MLPClassifier

    classifiers = {
        "logistic": LogisticRegression(
            C=1.0, max_iter=1000, penalty="l2", solver="saga", n_jobs=-1
        ),
        "naive_bayes": MultinomialNB(alpha=1.0),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=128,
            learning_rate="adaptive",
            max_iter=30,
            early_stopping=True,
            n_iter_no_change=5,
        ),
    }
    datasets["classifiers"] = {}
    for _dataset_name in datasets["vectorized_datasets"].keys():
        datasets["classifiers"][_dataset_name] = {}
        for _clf_name in classifiers.keys():
            datasets["classifiers"][_dataset_name][_clf_name] = {}
    return MLPClassifier, classifiers, copy


@app.cell
def _(classifiers, copy, datasets, tqdm):
    for _dataset_name, (X, y) in tqdm(datasets["vectorized_datasets"].items()):
        for _clf_name, clf in classifiers.items():
            if "train" in _dataset_name:
                print(f" Training `{_clf_name}` on dataset `{_dataset_name}`")
                this_clf = copy.deepcopy(clf)
                this_clf.fit(X, y)
                datasets["classifiers"][_dataset_name][_clf_name] = this_clf
    return


@app.cell
def _(datasets, pickle):
    if "classifiers" in datasets.keys():
        print("Saving Existing models...")
        with open("data/datasets-w-clfs.pkl", "wb") as _fp:
            pickle.dump(datasets, _fp)
            datasets_w_classifiers = datasets
    else:
        print("Loading existing models...")
        with open("data/datasets-w-clfs.pkl", "rb") as _fp:
            datasets_w_classifiers = pickle.load(_fp)

    return (datasets_w_classifiers,)


@app.cell
def _(datasets_w_classifiers):
    "classifiers" in datasets_w_classifiers.keys()
    return


@app.cell
def _(datasets_w_classifiers, precision_recall_curve):
    _dataset_name = "X_test_tfidf_non_letters"
    _trained_model_dataset_name = "X_train_tfidf_non_letters"
    _clf_name = "mlp"

    _X, _y = datasets_w_classifiers["vectorized_datasets"][_dataset_name]
    _clf = datasets_w_classifiers["classifiers"][_trained_model_dataset_name][_clf_name]
    _y_pred = _clf.predict(_X)
    _y_prob = _clf.predict_proba(_X)[:, 1]
    _y_true = _y

    _precision, _recall, _threshold = precision_recall_curve(_y_true, _y_prob)

    return


app._unparsable_cell(
    r"""
    for dataset_name, (X, y) in tqdm(datasets[\"vectorized_datasets\"].items()):
        for clf_name, clf in c
        if \"test\" in dataset_name:
            this_clf = datasets[\"classifiers\"][dataset_name][clf_name]
            y_pred = this_clf.predict(X, y)
            y_true = y
        
            print(f\" Classifier `{clf_name}` had accuracy: `{accuracy}` on dataset `{dataset_name}`\")
    """,
    name="_",
)


@app.cell
def _(datasets):
    # Fit MLP classifier on X_train_count_clean_stop dataset
    X_train_count_clean_stop, y_train_data = datasets["vectorized_datasets"][
        "X_train_count_clean_stop"
    ]
    return X_train_count_clean_stop, y_train_data


@app.cell
def _(MLPClassifier, X_train_count_clean_stop, y_train_data):
    mlp_classifier = MLPClassifier(
        hidden_layer_sizes=(256,),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate="adaptive",
        max_iter=30,
        early_stopping=True,
        n_iter_no_change=5,
    )

    print("Training MLP classifier on X_train_count_clean_stop dataset...")
    mlp_classifier.fit(X_train_count_clean_stop, y_train_data)
    print("Training completed!")
    return (mlp_classifier,)


@app.cell
def _(json, mlp_classifier):
    with open("data/test-w-clfs.pkl", "wb") as fp:
        json.dump(mlp_classifier, fp)
    return


@app.cell
def _(
    X_train_count_clean_stop,
    classification_report,
    datasets,
    f1_score,
    mlp_classifier,
    y_train_data,
):
    # Evaluate on test set
    X_test_count_clean_stop, y_test_data = datasets["vectorized_datasets"][
        "X_test_count_clean_stop"
    ]

    test_accuracy = mlp_classifier.score(X_test_count_clean_stop, y_test_data)
    train_accuracy = mlp_classifier.score(X_train_count_clean_stop, y_train_data)
    print("\nMLP Classifier Results on X_train_count_clean_stop:")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # Using your MLP classifier from the code above
    test_predictions = mlp_classifier.predict(X_test_count_clean_stop)

    # Calculate different F1 scores
    f1_macro = f1_score(y_test_data, test_predictions, average="macro")
    f1_micro = f1_score(y_test_data, test_predictions, average="micro")
    f1_weighted = f1_score(y_test_data, test_predictions, average="weighted")

    print("\nF1 Score Results:")
    print(f"Macro F1:     {f1_macro:.4f}")
    print(f"Micro F1:     {f1_micro:.4f}")
    print(f"Weighted F1:  {f1_weighted:.4f}")

    # Get detailed report with all metrics
    print("\nDetailed Classification Report:")
    print(classification_report(y_test_data, test_predictions))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
