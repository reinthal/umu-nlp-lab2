# /// script
# [tool.marimo.runtime]
# auto_instantiate = false
# ///

import marimo

__generated_with = "ai"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.model_selection import train_test_split

    # Load the 20 newsgroups dataset
    newsgroups = fetch_20newsgroups(
        subset="all", remove=("headers", "footers", "quotes")
    )

    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        newsgroups.data, newsgroups.target, test_size=0.2, random_state=42
    )

    # Display the number of samples in each set
    mo.md(f"""
    **20 Newsgroups Dataset Loaded**
    
    - Training samples: {len(X_train)}
    - Test samples: {len(X_test)}
    - Number of categories: {len(newsgroups.target_names)}
    """)
    return


if __name__ == "__main__":
    app.run()
