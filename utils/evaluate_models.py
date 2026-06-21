import numpy as np
import tensorflow as tf
import pandas as pd
from utils.data_loader import load_data

def evaluate_all_models():

    x_train, y_train, x_test, y_test = load_data()

    x_test_cnn = x_test.reshape(-1,28,28,1)
    x_test_rnn = x_test.reshape(-1,28,28)

    results = []

    # MLP
    mlp = tf.keras.models.load_model("results/models/mlp.h5")
    loss, acc = mlp.evaluate(x_test, y_test, verbose=0)
    results.append(["MLP", acc, loss])

    # CNN
    cnn = tf.keras.models.load_model("results/models/cnn.h5")
    loss, acc = cnn.evaluate(x_test_cnn, y_test, verbose=0)
    results.append(["CNN", acc, loss])

    # RNN
    rnn = tf.keras.models.load_model("results/models/rnn.h5")
    loss, acc = rnn.evaluate(x_test_rnn, y_test, verbose=0)
    results.append(["RNN", acc, loss])

    return pd.DataFrame(results, columns=["Model", "Accuracy", "Loss"])