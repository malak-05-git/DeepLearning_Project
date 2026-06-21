import tensorflow as tf

def build_rnn():
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, input_shape=(28,28)),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    return model