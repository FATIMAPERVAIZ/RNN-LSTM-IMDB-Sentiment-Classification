"""
RNN and LSTM Models
"""

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    LSTM,
    Dense
)

from config import VOCAB_SIZE, EMBEDDING_DIM


def build_rnn_model():

    model = Sequential()

    model.add(
        Embedding(
            input_dim=VOCAB_SIZE,
            output_dim=EMBEDDING_DIM
        )
    )

    model.add(
        SimpleRNN(64)
    )

    model.add(
        Dense(1, activation="sigmoid")
    )

    return model


def build_lstm_model():

    model = Sequential()

    model.add(
        Embedding(
            input_dim=VOCAB_SIZE,
            output_dim=EMBEDDING_DIM
        )
    )

    model.add(
        LSTM(64)
    )

    model.add(
        Dense(1, activation="sigmoid")
    )

    return model