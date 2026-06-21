import os
import tensorflow as tf

from models.mlp import build_mlp
from models.cnn import build_cnn
from models.rnn import build_rnn
from utils.data_loader import load_data

os.makedirs("results/models", exist_ok=True)

x_train, y_train, x_test, y_test = load_data()

# reshape CNN
x_train_cnn = x_train.reshape(-1,28,28,1)
x_test_cnn = x_test.reshape(-1,28,28,1)

# reshape RNN
x_train_rnn = x_train.reshape(-1,28,28)
x_test_rnn = x_test.reshape(-1,28,28)

# ---------------- MLP ----------------
mlp = build_mlp()

mlp.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_mlp = mlp.fit(
    x_train,
    y_train,
    epochs=12,
    batch_size=64,
    validation_split=0.1
)

mlp.save("results/models/mlp.h5")

# ---------------- CNN ----------------
cnn = build_cnn()
cnn.compile(optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

cnn.fit(x_train_cnn, y_train, epochs=15)
cnn.save("results/models/cnn.h5")

# ---------------- RNN ----------------
rnn = build_rnn()
rnn.compile(optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

rnn.fit(x_train_rnn, y_train, epochs=15)
rnn.save("results/models/rnn.h5")

print("✅ ALL MODELS TRAINED SUCCESSFULLY")