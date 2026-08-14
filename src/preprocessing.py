"""
Preprocessing for Sequential Data
"""

from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import MAX_LENGTH


def preprocess(x_train, x_test):

    print("\nPadding Sequences...")

    x_train = pad_sequences(
        x_train,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    x_test = pad_sequences(
        x_test,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    print("Training shape:", x_train.shape)
    print("Testing shape:", x_test.shape)

    return x_train, x_test