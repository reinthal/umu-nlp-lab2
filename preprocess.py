import pickle
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from tqdm import tqdm

nltk.download("stopwords")
nltk.download("punkt")

stop_words = set(stopwords.words("english"))
ps = PorterStemmer()


def clean_and_stem(
    doc: str,
    clean_stop_words: bool = True,
    include_stemming: bool = True,
    eliminate_non_letters: bool = True,
    convert_to_lowercase: bool = True,
) -> str:
    """
    Extended clean_and_stem function with configurable preprocessing options.

    Args:
        doc: Input document text
        clean_stop_words: Whether to remove stop words
        include_stemming: Whether to apply stemming
        eliminate_non_letters: Whether to remove tokens containing non-letter characters
        convert_to_lowercase: Whether to convert all words to lowercase

    Returns:
        Preprocessed document as a string
    """
    tokens = word_tokenize(doc)
    new_tokens = []
    for token in tokens:
        # Apply lowercase conversion if enabled
        if convert_to_lowercase:
            token = token.lower()

        # Apply filtering based on options
        should_keep = True

        # Check if token contains only letters (if enabled)
        if eliminate_non_letters and not token.isalpha():
            should_keep = False

        # Check if token is a stop word (if enabled)
        if clean_stop_words and token.lower() in stop_words:
            should_keep = False

        if should_keep:
            # Apply stemming if enabled
            if include_stemming:
                stemmed = ps.stem(token)
                new_tokens.append(stemmed)
            else:
                new_tokens.append(token)

    return " ".join(new_tokens)


class TextVectorizer:
    """
    A class for preprocessing and vectorizing text data with configurable options.

    This class handles both preprocessing (cleaning, stemming) and vectorization
    (count vectors or TF-IDF) of text data in a unified interface.
    """

    def __init__(
        self,
        clean_stop_words: bool = True,
        include_stemming: bool = True,
        eliminate_non_letters: bool = True,
        convert_to_lowercase: bool = True,
        vectorizer_type: str = "count",
        ngram_type: str = "unigram",
        min_df: int = 2,
        max_df: float = 0.95,
    ):
        """
        Initialize the TextVectorizer with preprocessing and vectorization options.

        Args:
            clean_stop_words: Whether to remove stop words
            include_stemming: Whether to apply stemming
            eliminate_non_letters: Whether to remove tokens with non-letter characters
            convert_to_lowercase: Whether to convert all words to lowercase
            vectorizer_type: Type of vectorizer - "count" or "tfidf"
            ngram_type: N-gram type - "unigram" or "bigram"
            min_df: Minimum document frequency for vectorizer
            max_df: Maximum document frequency for vectorizer
        """
        self.clean_stop_words = clean_stop_words
        self.include_stemming = include_stemming
        self.eliminate_non_letters = eliminate_non_letters
        self.convert_to_lowercase = convert_to_lowercase
        self.vectorizer_type = vectorizer_type
        self.ngram_type = ngram_type
        self.min_df = min_df
        self.max_df = max_df

        # Determine ngram_range based on ngram_type
        if self.ngram_type == "bigram":
            ngram_range = (1, 2)
        else:  # unigram
            ngram_range = (1, 1)

        # Initialize the appropriate vectorizer
        if self.vectorizer_type == "tfidf":
            self.vectorizer = TfidfVectorizer(
                min_df=min_df, max_df=max_df, ngram_range=ngram_range
            )
        else:  # count
            self.vectorizer = CountVectorizer(
                min_df=min_df, max_df=max_df, ngram_range=ngram_range
            )

        self.is_fitted = False

    def preprocess_document(self, doc: str) -> str:
        """
        Preprocess a single document using the configured options.

        Args:
            doc: Input document text

        Returns:
            Preprocessed document
        """
        return clean_and_stem(
            doc,
            clean_stop_words=self.clean_stop_words,
            include_stemming=self.include_stemming,
            eliminate_non_letters=self.eliminate_non_letters,
            convert_to_lowercase=self.convert_to_lowercase,
        )

    def preprocess_corpus(
        self, corpus: list[str], show_progress: bool = True
    ) -> list[str]:
        """
        Preprocess an entire corpus of documents.

        Args:
            corpus: List of document strings
            show_progress: Whether to show progress bar

        Returns:
            List of preprocessed document strings
        """
        if show_progress:
            return [
                self.preprocess_document(doc)
                for doc in tqdm(corpus, desc="Preprocessing")
            ]
        else:
            return [self.preprocess_document(doc) for doc in corpus]

    def fit_transform(self, X_train: list[str], show_progress: bool = True):
        """
        Preprocess and vectorize training data.

        Args:
            X_train: List of training document strings
            show_progress: Whether to show progress bar

        Returns:
            Vectorized training data (sparse matrix)
        """
        # Preprocess the training data
        X_train_preprocessed = self.preprocess_corpus(
            X_train, show_progress=show_progress
        )

        # Fit and transform with the vectorizer
        X_train_vectorized = self.vectorizer.fit_transform(X_train_preprocessed)
        self.is_fitted = True

        return X_train_vectorized

    def transform(self, X_test: list[str], show_progress: bool = True):
        """
        Preprocess and vectorize test data using fitted vectorizer.

        Args:
            X_test: List of test document strings
            show_progress: Whether to show progress bar

        Returns:
            Vectorized test data (sparse matrix)

        Raises:
            ValueError: If vectorizer has not been fitted yet
        """
        if not self.is_fitted:
            raise ValueError(
                "Vectorizer must be fitted before transforming test data."
                "Call fit_transform first."
            )

        # Preprocess the test data
        X_test_preprocessed = self.preprocess_corpus(
            X_test, show_progress=show_progress
        )

        # Transform with the fitted vectorizer
        X_test_vectorized = self.vectorizer.transform(X_test_preprocessed)

        return X_test_vectorized

    def get_feature_names(self):
        """
        Get feature names from the fitted vectorizer.

        Returns:
            Array of feature names

        Raises:
            ValueError: If vectorizer has not been fitted yet
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before getting feature names.")

        return self.vectorizer.get_feature_names_out()

    def __repr__(self) -> str:
        return (
            f"TextVectorizer("
            f"clean_stop_words={self.clean_stop_words}, "
            f"include_stemming={self.include_stemming}, "
            f"eliminate_non_letters={self.eliminate_non_letters}, "
            f"convert_to_lowercase={self.convert_to_lowercase}, "
            f"vectorizer_type='{self.vectorizer_type}', "
            f"ngram_type='{self.ngram_type}'"
            f")"
        )


def main() -> None:
    # Load the 20 newsgroups dataset
    newsgroups = fetch_20newsgroups(
        subset="all", remove=("headers", "footers", "quotes")
    )

    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        newsgroups.data, newsgroups.target, test_size=0.2, random_state=42
    )

    print("=" * 80)
    print("Testing TextVectorizer class with different configurations")
    print("=" * 80)

    # Test 1: Count vectorizer with full preprocessing (original behavior)
    print("\n1. Count vectorizer with stop words removed")
    vec_count_clean_stop = TextVectorizer(
        clean_stop_words=True,
        include_stemming=False,
        eliminate_non_letters=False,
        convert_to_lowercase=False,
        vectorizer_type="count",
        ngram_type="unigram",
    )
    X_train_count_clean_stop = vec_count_clean_stop.fit_transform(X_train)
    X_test_count_clean_stop = vec_count_clean_stop.transform(X_test)
    print(f"Training shape: {X_train_count_clean_stop.shape}")
    print(f"Test shape: {X_test_count_clean_stop.shape}")

    print("\n" + "=" * 80)
    print("2. TF-IDF vectorizer with stop words removed")

    vec_tfidf_clean_stop = TextVectorizer(
        clean_stop_words=True,
        include_stemming=False,
        eliminate_non_letters=False,
        convert_to_lowercase=False,
        vectorizer_type="tfidf",
        ngram_type="unigram",
    )
    X_train_tfidf_clean_stop = vec_tfidf_clean_stop.fit_transform(X_train)
    X_test_tfidf_clean_stop = vec_tfidf_clean_stop.transform(X_test)
    print(f"Training shape: {X_train_tfidf_clean_stop.shape}")
    print(f"Test shape: {X_test_tfidf_clean_stop.shape}")

    print("\n" + "=" * 80)
    print("3. Count vectorizer with stemming")

    vec_count_stemming = TextVectorizer(
        clean_stop_words=False,
        include_stemming=True,
        eliminate_non_letters=False,
        convert_to_lowercase=False,
        vectorizer_type="count",
        ngram_type="unigram",
    )
    X_train_count_stemming = vec_count_stemming.fit_transform(X_train)
    X_test_count_stemming = vec_count_stemming.transform(X_test)
    print(f"Training shape: {X_train_count_stemming.shape}")
    print(f"Test shape: {X_test_count_stemming.shape}")

    print("\n" + "=" * 80)
    print("4. TF-IDF vectorizer with stemming")

    vec_tfidf_stemming = TextVectorizer(
        clean_stop_words=False,
        include_stemming=True,
        eliminate_non_letters=False,
        convert_to_lowercase=False,
        vectorizer_type="tfidf",
        ngram_type="unigram",
    )
    X_train_tfidf_stemming = vec_tfidf_stemming.fit_transform(X_train)
    X_test_tfidf_stemming = vec_tfidf_stemming.transform(X_test)
    print(f"Training shape: {X_train_tfidf_stemming.shape}")
    print(f"Test shape: {X_test_tfidf_stemming.shape}")
    print("\n" + "=" * 80)
    print("5. Count vectorizer with eliminate non letters")

    vec_count_non_letters = TextVectorizer(
        clean_stop_words=False,
        include_stemming=False,
        eliminate_non_letters=True,
        convert_to_lowercase=False,
        vectorizer_type="count",
        ngram_type="unigram",
    )
    X_train_count_non_letters = vec_count_non_letters.fit_transform(X_train)
    X_test_count_non_letters = vec_count_non_letters.transform(X_test)
    print(f"Training shape: {X_train_count_non_letters.shape}")
    print(f"Test shape: {X_test_count_non_letters.shape}")
    print("\n" + "=" * 80)

    print("6. TF-IDF vectorizer with eliminate non letters")

    vec_tfidf_non_letters = TextVectorizer(
        clean_stop_words=False,
        include_stemming=False,
        eliminate_non_letters=True,
        convert_to_lowercase=False,
        vectorizer_type="tfidf",
        ngram_type="unigram",
    )
    X_train_tfidf_non_letters = vec_tfidf_non_letters.fit_transform(X_train)
    X_test_tfidf_non_letters = vec_tfidf_non_letters.transform(X_test)
    print(f"Training shape: {X_train_tfidf_non_letters.shape}")
    print(f"Test shape: {X_test_tfidf_non_letters.shape}")

    print("\n" + "=" * 80)
    print("7. Count vectorizer with lowercase")

    vec_count_lowercase = TextVectorizer(
        clean_stop_words=False,
        include_stemming=False,
        eliminate_non_letters=False,
        convert_to_lowercase=True,
        vectorizer_type="count",
        ngram_type="unigram",
    )
    X_train_count_lowercase = vec_count_lowercase.fit_transform(X_train)
    X_test_count_lowercase = vec_count_lowercase.transform(X_test)
    print(f"Training shape: {X_train_count_lowercase.shape}")
    print(f"Test shape: {X_test_count_lowercase.shape}")

    print("\n" + "=" * 80)
    print("8. TF-IDF vectorizer with lowercase")
    vec_tfidf_lowercase = TextVectorizer(
        clean_stop_words=False,
        include_stemming=False,
        eliminate_non_letters=False,
        convert_to_lowercase=True,
        vectorizer_type="tfidf",
        ngram_type="unigram",
    )
    X_train_tfidf_lowercase = vec_tfidf_lowercase.fit_transform(X_train)
    X_test_tfidf_lowercase = vec_tfidf_lowercase.transform(X_test)
    print(f"Training shape: {X_train_tfidf_lowercase.shape}")
    print(f"Test shape: {X_test_tfidf_lowercase.shape}")
    # Serialize datasets to disk
    print("\n" + "=" * 80)
    print("Serializing datasets to ./data directory...")
    print("=" * 80)
    datasets = {
        "vectorized_datasets": {
            "X_train_count_clean_stop": (X_train_count_clean_stop, y_train),
            "X_test_count_clean_stop": (X_test_count_clean_stop, y_test),
            "X_train_tfidf_clean_stop": (X_train_tfidf_clean_stop, y_train),
            "X_test_tfidf_clean_stop": (X_test_tfidf_clean_stop, y_test),
            "X_train_count_stemming": (X_train_count_stemming, y_train),
            "X_test_count_stemming": (X_test_count_stemming, y_test),
            "X_train_tfidf_stemming": (X_train_tfidf_stemming, y_train),
            "X_test_tfidf_stemming": (X_test_tfidf_stemming, y_test),
            "X_train_count_non_letters": (X_train_count_non_letters, y_train),
            "X_test_count_non_letters": (X_test_count_non_letters, y_test),
            "X_train_tfidf_non_letters": (X_train_tfidf_non_letters, y_train),
            "X_test_tfidf_non_letters": (X_test_tfidf_non_letters, y_test),
            "X_train_count_lowercase": (X_train_count_lowercase, y_train),
            "X_test_count_lowercase": (X_test_count_lowercase, y_test),
            "X_train_tfidf_lowercase": (X_train_tfidf_lowercase, y_train),
            "X_test_tfidf_lowercase": (X_test_tfidf_lowercase, y_test),
        },
        "vectorizers": {
            "count_clean_stop_vectorizer": vec_count_clean_stop,
            "tfidf_clean_stop_vectorizer": vec_tfidf_clean_stop,
            "count_stemming_vectorizer": vec_count_stemming,
            "tfidf_stemming_vectorizer": vec_tfidf_stemming,
            "count_non_letters_vectorizer": vec_count_non_letters,
            "tfidf_non_letters_vectorizer": vec_tfidf_non_letters,
            "count_lowercase_vectorizer": vec_count_lowercase,
            "tfidf_lowercase_vectorizer": vec_tfidf_lowercase,
        },
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    # Create data directory if it doesn't exist
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    with open(data_dir / "datasets.pkl", "wb") as f:
        pickle.dump(datasets, f)
    print(f"\nAll datasets saved to {data_dir.absolute()}")


if __name__ == "__main__":
    main()
