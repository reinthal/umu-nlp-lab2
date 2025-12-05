import pickle
from pathlib import Path
from statistics import mean

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from tqdm import tqdm

nltk.download("stopwords")
nltk.download("punkt")

stop_words = set(stopwords.words("english"))
ps = PorterStemmer()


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


def main() -> None:
    X_train_cleaned = []
    X_test_cleaned = []
    # Load the 20 newsgroups dataset
    newsgroups = fetch_20newsgroups(
        subset="all", remove=("headers", "footers", "quotes")
    )

    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        newsgroups.data, newsgroups.target, test_size=0.2, random_state=42
    )

    print("Cleaning and stemming training data...")
    for doc in tqdm(X_train, desc="Processing train"):
        X_train_cleaned.append(clean_and_stem(doc))

    print("Cleaning and stemming test data...")
    for doc in tqdm(X_test, desc="Processing test"):
        X_test_cleaned.append(clean_and_stem(doc))

    # mean doc length measured as token count (words)
    print(
        f"Mean doc length before/after (Train) "
        f"{mean([len(doc.split()) for doc in X_train]):.2f}, "
        f"{mean([len(doc.split()) for doc in X_train_cleaned]):.2f}"
    )
    print(
        f"Mean doc length before/after (Test) "
        f"{mean([len(doc.split()) for doc in X_test]):.2f}, "
        f"{mean([len(doc.split()) for doc in X_test_cleaned]):.2f}"
    )

    # Create data directory if it doesn't exist
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)

    # Serialize datasets to disk
    print("\nSerializing datasets to ./data directory...")
    datasets = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_cleaned": X_train_cleaned,
        "X_test_cleaned": X_test_cleaned,
    }

    for name, data in tqdm(datasets.items(), desc="Saving datasets"):
        with open(data_dir / f"{name}.pkl", "wb") as f:
            pickle.dump(data, f)

    print(f"\nAll datasets saved to {data_dir.absolute()}")


if __name__ == "__main__":
    main()
