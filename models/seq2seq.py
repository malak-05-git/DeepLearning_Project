import tensorflow as tf

def build_seq2seq():
    encoder = tf.keras.layers.LSTM(64, return_state=True)
    decoder = tf.keras.layers.LSTM(64, return_sequences=True)
    return encoder, decoder