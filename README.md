# RNN and LSTM Sentiment Classification

## Overview

This project compares two recurrent neural network architectures for binary sentiment classification on the IMDB movie reviews dataset:

- Simple Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)

It covers text preprocessing, embedding layers, model training, evaluation, and result comparison.

---

## Dataset

The project uses the IMDB Movie Reviews dataset from TensorFlow/Keras.

| Dataset | Samples |
| --- | ---: |
| Training | 25,000 |
| Testing | 25,000 |
| Total | 50,000 |

The task is binary sentiment classification:

| Label | Sentiment |
| --- | --- |
| 0 | Negative |
| 1 | Positive |

### Dataset characteristics

- 50,000 reviews
- Balanced dataset (50% positive, 50% negative)
- Reviews are tokenized and padded
- Vocabulary is limited to the 10,000 most frequent words

---

## Preprocessing

Raw text is converted into numerical sequences so the model can process it.

### Steps

1. Tokenization
2. Vocabulary limiting
3. Sequence padding and truncation

### Sequence configuration

| Parameter | Value |
| --- | --- |
| Maximum sequence length | 200 tokens |
| Vocabulary size | 10,000 |
| Padding strategy | Post-padding |
| Truncation strategy | Post-truncation |

### Processing details

- Reviews shorter than 200 tokens are padded with zeros.
- Reviews longer than 200 tokens are truncated.
- Final shapes:
  - Training: (25,000, 200)
  - Testing: (25,000, 200)

An embedding layer converts token IDs into dense vectors the model learns during training.

---

## Model architectures

### Simple RNN

Input Sequence -> Embedding -> Simple RNN -> Dense -> Sigmoid

| Layer | Configuration |
| --- | --- |
| Input | Sequence of 200 token indices |
| Embedding | 10,000 vocab × 64 dimensions |
| Simple RNN | 32 units, tanh activation |
| Dense | 1 unit, sigmoid activation |

A simple RNN processes input one step at a time but struggles with long-term dependencies because of the vanishing gradient problem.

### LSTM

Input Sequence -> Embedding -> LSTM -> Dense -> Sigmoid

| Layer | Configuration |
| --- | --- |
| Input | Sequence of 200 token indices |
| Embedding | 10,000 vocab × 64 dimensions |
| LSTM | 64 units, tanh activation |
| Dense | 1 unit, sigmoid activation |

LSTM uses gates to decide what information to forget, store, and pass forward, which makes it better suited for long-term dependencies.

---

## Training configuration

Both models are trained using the same settings for a fair comparison.

| Parameter | Value |
| --- | --- |
| Optimizer | Adam |
| Loss function | Binary crossentropy |
| Metric | Accuracy |
| Epochs | 5 |
| Batch size | 128 |
| Validation split | 20% |

---

## Results

### RNN results

| Metric | Value |
| --- | ---: |
| Training accuracy | 67.39% |
| Validation accuracy | 50.06% |
| Test accuracy | 51.13% |
| Test loss | 0.7958 |

| | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| Actual Negative | 4,834 | 7,666 |
| Actual Positive | 4,552 | 7,948 |

The RNN performed near random chance and showed poor generalization.

### LSTM results

| Metric | Value |
| --- | ---: |
| Training accuracy | 85.73% |
| Validation accuracy | 84.60% |
| Test accuracy | 81.97% |
| Test loss | 0.4210 |

| | Predicted Negative | Predicted Positive |
| --- | ---: | ---: |
| Actual Negative | 11,176 | 1,324 |
| Actual Positive | 3,184 | 9,316 |

The LSTM significantly outperformed the RNN on unseen data.

---

## RNN vs LSTM comparison

| Metric | RNN | LSTM | Improvement |
| --- | ---: | ---: | ---: |
| Training accuracy | 67.39% | 85.73% | +18.34% |
| Validation accuracy | 50.06% | 84.60% | +34.54% |
| Test accuracy | 51.13% | 81.97% | +30.84% |
| Test loss | 0.7958 | 0.4210 | -0.3748 |

### Key observations

- The RNN struggled with long-term dependencies and showed poor generalization.
- The LSTM learned sentiment patterns more effectively and achieved much better performance.
- LSTM is better suited for sequential text data than a basic RNN.

---

## Evaluation metrics

The models are evaluated with several metrics:

| Metric | Description |
| --- | --- |
| Accuracy | Percentage of correctly classified samples |
| Precision | Proportion of predicted positives that were truly positive |
| Recall | Proportion of actual positives that were correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Breakdown of true vs predicted labels |
| Loss | Training/validation learning progress |

---

## Project structure

```text
RNN_LSTM/
├── main.py                  # Main execution script
├── config.py                # Configuration values
├── requirements             # Dependency list
├── README.md                # Project documentation
├── src/
│   ├── data_loader.py       # IMDB data loading
│   ├── preprocessing.py     # Tokenization and padding
│   ├── model.py             # RNN/LSTM model definitions
│   ├── trainer.py           # Model training logic
│   ├── evaluator.py         # Evaluation metrics
│   ├── visualization.py     # Training result plots
│   └── prediction.py        # Prediction helpers
├── models/
│   ├── rnn_model.keras
│   └── lstm_model.keras
├── outputs/
│   ├── rnn_accuracy.png
│   ├── rnn_loss.png
│   ├── lstm_accuracy.png
│   ├── lstm_loss.png
│   └── comparison.png
└── .venv/                   # Virtual environment (optional)
```

---

## Installation

### 1) Create a virtual environment

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
```

#### macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements
```

### 3) Run the project

```bash
python main.py
```

---

## Requirements

```txt
tensorflow>=2.12.0
numpy>=1.23.0
matplotlib>=3.5.0
scikit-learn>=1.2.0
```

---

## Execution flow

The project does the following:

1. Loads the IMDB dataset
2. Preprocesses the reviews
3. Builds and trains the RNN model
4. Evaluates the RNN model
5. Builds and trains the LSTM model
6. Evaluates the LSTM model
7. Generates accuracy/loss plots
8. Saves the trained models to the models folder

---

## Technologies used

| Technology | Purpose |
| --- | --- |
| Python 3.8+ | Programming language |
| TensorFlow/Keras | Deep learning framework |
| NumPy | Numerical processing |
| Matplotlib | Visualization |
| Scikit-learn | Evaluation metrics |

---

## Key learning outcomes

- Sequential data processing for text
- Tokenization and encoding of reviews
- Padding and sequence handling
- Embedding layers for word representations
- RNN architecture behavior and limitations
- LSTM advantages for long-range dependencies
- Model evaluation and comparison

---

## Conclusion

This project clearly demonstrates that LSTM performs better than a simple RNN for sentiment classification because it is better at handling long-term dependencies and retaining relevant information across a review.

---

## License

This project is intended for educational and research purposes.

## Acknowledgments

- IMDB dataset by Stanford University
- TensorFlow/Keras documentation
- Deep learning researchers and practitioners
