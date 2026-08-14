"""
Load IMDB Dataset
"""

from tensorflow.keras.datasets import imdb


def load_data(vocab_size):

    print("\nLoading IMDB Dataset...")

    (x_train, y_train), (x_test, y_test) = imdb.load_data(
        num_words=vocab_size
    )

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")

    return x_train, y_train, x_test, y_test