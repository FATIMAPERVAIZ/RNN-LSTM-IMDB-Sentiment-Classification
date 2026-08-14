"""
Sample Text Predictions
"""

import numpy as np

from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import MAX_LENGTH


def predict_review(
        model,
        review_sequence
):

    sequence = pad_sequences(
        [review_sequence],
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    probability = model.predict(
        sequence,
        verbose=0
    )[0][0]

    if probability >= 0.5:

        prediction = "Positive"

    else:

        prediction = "Negative"

    print(
        f"Probability: {probability:.4f}"
    )

    print(
        f"Prediction: {prediction}"
    )