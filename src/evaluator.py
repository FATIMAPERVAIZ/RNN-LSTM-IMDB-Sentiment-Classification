"""
Model Evaluation
"""

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


def evaluate_model(model, x_test, y_test):

    print("\nEvaluating Model...")

    loss, accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    probabilities = model.predict(
        x_test,
        verbose=0
    )

    predictions = (probabilities >= 0.5).astype(int).flatten()

    print("\nClassification Report\n")

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    print("\nConfusion Matrix\n")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )