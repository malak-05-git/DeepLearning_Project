import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

from utils.data_loader import load_data

def get_confusion_matrix(model_path, model_type):

    # load data
    x_train, y_train, x_test, y_test = load_data()

    # reshape selon modèle
    if model_type == "CNN":
        x_test_input = x_test.reshape(-1, 28, 28, 1)
    else:
        x_test_input = x_test.reshape(-1, 28, 28)

    # load model
    model = tf.keras.models.load_model(model_path)

    # predictions
    y_pred = model.predict(x_test_input)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred_classes)

    return cm