# /// script
# [tool.marimo.runtime]
# auto_instantiate = false
# ///

import marimo

__generated_with = "0.18.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import pickle
    from pathlib import Path

    import marimo as mo
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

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

    with open(data_dir / "X_train.pkl", "rb") as f:
        X_train = pickle.load(f)
    with open(data_dir / "X_test.pkl", "rb") as f:
        X_test = pickle.load(f)
    with open(data_dir / "y_train.pkl", "rb") as f:
        y_train = pickle.load(f)
    with open(data_dir / "y_test.pkl", "rb") as f:
        y_test = pickle.load(f)
    with open(data_dir / "X_train_cleaned.pkl", "rb") as f:
        X_train_cleaned = pickle.load(f)
    with open(data_dir / "X_test_cleaned.pkl", "rb") as f:
        X_test_cleaned = pickle.load(f)

    # Get number of unique categories
    num_categories = len(set(y_train) | set(y_test))

    # Display the number of samples in each set
    mo.md(f"""
    **20 Newsgroups Dataset Loaded from Disk**

    - Training samples: {len(X_train)} (cleaned: {len(X_train_cleaned)})
    - Test samples: {len(X_test)} (cleaned: {len(X_test_cleaned)})
    - Number of categories: {num_categories}

    **Available datasets:**
    - `X_train`, `X_test`: Original text data
    - `X_train_cleaned`, `X_test_cleaned`: Cleaned and stemmed text data
    - `y_train`, `y_test`: Labels
    """)
    return (
        X_test,
        X_test_cleaned,
        X_train,
        X_train_cleaned,
        count_cleaned_vectorizer,
        count_vectorizer,
        fetch_20newsgroups,
        get_count,
        num_categories,
        tfidf_cleaned_vectorizer,
        tfidf_vectorizer,
    )


@app.cell
def _(ps):
    ps.stem("bigger")
    return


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

    return clean_and_stem, ps


@app.cell
def _(
    X_test,
    X_test_cleaned,
    X_train,
    X_train_cleaned,
    count_cleaned_vectorizer,
    count_vectorizer,
    tfidf_cleaned_vectorizer,
    tfidf_vectorizer,
):
    X_train_count = count_vectorizer.fit_transform(X_train)
    X_test_count = count_vectorizer.transform(X_test)

    X_train_cleaned_count = count_cleaned_vectorizer.fit_transform(X_train_cleaned)
    X_test_cleaned_count = count_cleaned_vectorizer.transform(X_test_cleaned)

    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)

    X_train_cleaned_tfidf = tfidf_cleaned_vectorizer.fit_transform(X_train_cleaned)
    X_test_cleaned_tfidf = tfidf_cleaned_vectorizer.transform(X_test_cleaned)

    return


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
def _():
    return


if __name__ == "__main__":
    app.run()
