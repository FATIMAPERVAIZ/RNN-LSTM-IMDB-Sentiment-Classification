"""
Training Functions
"""

from config import EPOCHS, BATCH_SIZE


def train_model(model, x_train, y_train, model_path):

    print("\nCompiling Model...")

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("\nTraining Model...")

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    model.save(model_path)

    print("\nModel Saved Successfully.")

    return history