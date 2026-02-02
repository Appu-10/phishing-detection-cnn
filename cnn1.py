# cnn1.py
# -------------------------------
# URL Phishing Detection - Preprocessing
# -------------------------------

import os
import pandas as pd
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# Debug: show working directory
# -------------------------------
print("CWD:", os.getcwd())

# -------------------------------
# Load dataset
# -------------------------------
DATASET_PATH = "url_dataset.csv"

data = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully")
print("Dataset shape:", data.shape)

# -------------------------------
# IMPORTANT:
# Your CSV must have these columns
#   - 'url'   → URL string
#   - 'label' → 0 (legitimate), 1 (phishing)
# -------------------------------
print("Columns:", data.columns)

# -------------------------------
# Clean data
# -------------------------------
data = data.dropna()
data["url"] = data["url"].astype(str)

# -------------------------------
# Extract features and labels
# -------------------------------
urls = data["url"].values
labels = data["label"].values

# -------------------------------
# Tokenization (character-level)
# -------------------------------
MAX_NUM_WORDS = 5000
MAX_SEQUENCE_LENGTH = 200

tokenizer = Tokenizer(
    num_words=MAX_NUM_WORDS,
    char_level=True,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(urls)

sequences = tokenizer.texts_to_sequences(urls)

padded_sequences = pad_sequences(
    sequences,
    maxlen=MAX_SEQUENCE_LENGTH,
    padding="post",
    truncating="post"
)

# -------------------------------
# Final outputs (USED BY train_cnn.py)
# -------------------------------
X = padded_sequences
y = labels

print("✅ Data preprocessing completed")
print("X shape:", X.shape)
print("y shape:", y.shape)
