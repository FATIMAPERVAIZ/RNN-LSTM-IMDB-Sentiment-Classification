"""
Main File
"""

from config import (
    VOCAB_SIZE,
    RNN_MODEL_PATH,
    LSTM_MODEL_PATH
)

from src.data_loader import load_data

from src.preprocessing import preprocess

from src.model import (
    build_rnn_model,
    build_lstm_model
)

from src.trainer import train_model

from src.evaluator import evaluate_model

from src.visualization import (
    plot_accuracy,
    plot_loss
)


def main():

    # -------------------------
    # Load Dataset
    # -------------------------

    x_train, y_train, x_test, y_test = load_data(
        VOCAB_SIZE
    )

    # -------------------------
    # Preprocessing
    # -------------------------

    x_train, x_test = preprocess(
        x_train,
        x_test
    )

    # -------------------------
    # RNN
    # -------------------------

    print("\n========================")
    print("Training RNN")
    print("========================")

    rnn_model = build_rnn_model()

    rnn_history = train_model(
        rnn_model,
        x_train,
        y_train,
        RNN_MODEL_PATH
    )

    evaluate_model(
        rnn_model,
        x_test,
        y_test
    )

    plot_accuracy(
        rnn_history,
        "outputs/rnn_accuracy.png"
    )

    plot_loss(
        rnn_history,
        "outputs/rnn_loss.png"
    )

    # -------------------------
    # LSTM
    # -------------------------

    print("\n========================")
    print("Training LSTM")
    print("========================")

    lstm_model = build_lstm_model()

    lstm_history = train_model(
        lstm_model,
        x_train,
        y_train,
        LSTM_MODEL_PATH
    )

    evaluate_model(
        lstm_model,
        x_test,
        y_test
    )

    plot_accuracy(
        lstm_history,
        "outputs/lstm_accuracy.png"
    )

    plot_loss(
        lstm_history,
        "outputs/lstm_loss.png"
    )


if __name__ == "__main__":
    main()