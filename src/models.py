"""The seven deep learning models compared in this study (Keras)."""
import keras
from keras import layers


def _head(x, drop=0.3):
    x = layers.Dropout(drop)(x)
    x = layers.Dense(32, activation='relu')(x)
    return layers.Dense(1, activation='sigmoid')(x)


def dnn(shape):
    inp = keras.Input(shape)
    x = layers.Flatten()(inp)                       # ignores time order on purpose
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    return keras.Model(inp, _head(x), name='DNN')


def _conv_block(x):
    x = layers.Conv1D(32, 5, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv1D(64, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return layers.MaxPooling1D(2)(x)


def cnn1d(shape):
    inp = keras.Input(shape)
    x = _conv_block(inp)
    x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inp, _head(x), name='1D-CNN')


def lstm(shape):
    inp = keras.Input(shape)
    x = layers.LSTM(64)(inp)
    return keras.Model(inp, _head(x), name='LSTM')


def gru(shape):
    inp = keras.Input(shape)
    x = layers.GRU(64)(inp)
    return keras.Model(inp, _head(x), name='GRU')


def cnn_lstm(shape):
    inp = keras.Input(shape)
    x = _conv_block(inp)
    x = layers.LSTM(64)(x)
    return keras.Model(inp, _head(x), name='CNN-LSTM')


class AttentionPool(layers.Layer):
    """Additive attention: score every time step, softmax, weighted sum."""
    def build(self, input_shape):
        d = input_shape[-1]
        self.W = self.add_weight(shape=(d, d), initializer='glorot_uniform', name='W')
        self.b = self.add_weight(shape=(d,), initializer='zeros', name='b')
        self.v = self.add_weight(shape=(d, 1), initializer='glorot_uniform', name='v')

    def call(self, h):
        e = keras.ops.tanh(keras.ops.matmul(h, self.W) + self.b)      # (B, T, d)
        a = keras.ops.softmax(keras.ops.matmul(e, self.v), axis=1)    # (B, T, 1)
        return keras.ops.sum(a * h, axis=1)                           # (B, d)


def cnn_bilstm_att(shape):
    inp = keras.Input(shape)
    x = _conv_block(inp)
    x = layers.Bidirectional(layers.LSTM(32, return_sequences=True))(x)
    x = AttentionPool()(x)
    return keras.Model(inp, _head(x), name='CNN-BiLSTM-Att')


class PositionalEmbedding(layers.Layer):
    def build(self, input_shape):
        self.pos = self.add_weight(shape=(input_shape[1], input_shape[2]),
                                   initializer='random_normal', name='pos')

    def call(self, x):
        return x + self.pos


def transformer(shape, d_model=32, heads=4, blocks=2):
    inp = keras.Input(shape)
    x = layers.Dense(d_model)(inp)
    x = PositionalEmbedding()(x)
    for _ in range(blocks):
        a = layers.MultiHeadAttention(heads, key_dim=d_model // heads, dropout=0.1)(x, x)
        x = layers.LayerNormalization()(x + a)
        f = layers.Dense(64, activation='relu')(x)
        f = layers.Dense(d_model)(f)
        x = layers.LayerNormalization()(x + f)
    x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inp, _head(x), name='Transformer')


MODELS = {
    'DNN': dnn, '1D-CNN': cnn1d, 'LSTM': lstm, 'GRU': gru,
    'CNN-LSTM': cnn_lstm, 'CNN-BiLSTM-Att': cnn_bilstm_att, 'Transformer': transformer,
}
