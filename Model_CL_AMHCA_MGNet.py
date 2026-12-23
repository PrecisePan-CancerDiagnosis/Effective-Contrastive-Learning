import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from Evaluation_All import evaluation, Score_To_OneHot

Activation_Functions = ['relu', 'tanh', 'sigmoid', 'elu', 'swish']


class RMSNorm(layers.Layer):
    def __init__(self, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps

    def build(self, input_shape):
        self.scale = self.add_weight(name='scale', shape=(input_shape[-1],), initializer='zeros')
        super().build(input_shape)

    def call(self, x):
        var = tf.reduce_mean(tf.square(x), axis=-1, keepdims=True)
        return x * tf.math.rsqrt(var + self.eps) * (1.0 + self.scale)


class PositionEmbedding(layers.Layer):
    def build(self, input_shape):
        self.pos = self.add_weight(name='pos', shape=(1, input_shape[1], input_shape[2]),
                                   initializer=tf.keras.initializers.RandomNormal(stddev=0.02))
        super().build(input_shape)

    def call(self, x):
        return x + self.pos


def gemma_block(x, dim, num_heads, ff_mult=2):
    y = RMSNorm()(x)
    y = layers.MultiHeadAttention(num_heads=num_heads, key_dim=dim // num_heads)(y, y)
    x = layers.Add()([x, y])
    y = RMSNorm()(x)
    gate = layers.Dense(dim * ff_mult, activation='gelu')(y)            # GeGLU feed-forward
    val = layers.Dense(dim * ff_mult)(y)
    y = layers.Multiply()([gate, val])
    y = layers.Dense(dim)(y)
    return layers.Add()([x, y])


class AdaptiveMultiHeadCrossAttention(layers.Layer):
    def __init__(self, dim, num_heads=4, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.h = num_heads
        self.dk = dim // num_heads
        self.wq = layers.Dense(dim)
        self.wk = layers.Dense(dim)
        self.wv = layers.Dense(dim)
        self.wo = layers.Dense(dim)
        self.head_gate = layers.Dense(num_heads)        # adaptive (input dependent) head weights
        self.norm_q = RMSNorm()
        self.norm_kv = RMSNorm()

    def split(self, x):
        B, T = tf.shape(x)[0], tf.shape(x)[1]
        return tf.transpose(tf.reshape(x, [B, T, self.h, self.dk]), [0, 2, 1, 3])

    def call(self, query, context):
        q_in = self.norm_q(query)
        kv = self.norm_kv(context)
        Q, K, V = self.split(self.wq(q_in)), self.split(self.wk(kv)), self.split(self.wv(kv))
        att = tf.nn.softmax(tf.matmul(Q, K, transpose_b=True) / np.sqrt(self.dk), axis=-1)
        out = tf.matmul(att, V)                                                     # (B, h, Tq, dk)
        g = tf.nn.softmax(self.head_gate(tf.reduce_mean(q_in, axis=1)), axis=-1) * self.h   # (B, h)
        out = out * g[:, :, None, None]
        B, Tq = tf.shape(query)[0], tf.shape(query)[1]
        out = tf.reshape(tf.transpose(out, [0, 2, 1, 3]), [B, Tq, self.dim])
        return query + self.wo(out)


def cl_amhca_mgnet_model(input_size=(128, 128, 3), n_class=3, hidden=128, activation='relu', dim=128,
                         num_heads=4, patch=8, proj_dim=64):
    inputs = layers.Input(input_size)
    x = layers.Rescaling(1. / 255)(inputs)

    # MedGemma style vision encoder (patch embedding + Gemma transformer blocks)
    v = layers.Conv2D(dim, patch, strides=patch, padding='same')(x)
    v = layers.Reshape((-1, dim))(v)
    v = PositionEmbedding()(v)
    v = gemma_block(v, dim, num_heads)
    v = gemma_block(v, dim, num_heads)

    # Multi-scale convolutional token branch
    c = layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(x)
    c = layers.BatchNormalization()(c)
    c = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(c)
    c = layers.BatchNormalization()(c)
    c = layers.Conv2D(dim, 3, strides=2, padding='same', activation='relu')(c)
    c1 = layers.Reshape((-1, dim))(c)                                          # 1/8 scale tokens
    c2 = layers.Reshape((-1, dim))(layers.AveragePooling2D(2)(c))              # 1/16 scale tokens
    c = layers.Concatenate(axis=1)([c1, c2])

    # Adaptive multi-head cross-attention (both directions)
    v2 = AdaptiveMultiHeadCrossAttention(dim, num_heads)(v, c)
    c3 = AdaptiveMultiHeadCrossAttention(dim, num_heads)(c, v)
    v2 = gemma_block(v2, dim, num_heads)

    f = layers.Concatenate()([layers.GlobalAveragePooling1D()(v2), layers.GlobalAveragePooling1D()(c3)])
    f = RMSNorm()(f)
    h = layers.Dense(hidden, activation=activation)(f)
    h = layers.Dropout(0.3)(h)
    prob = layers.Dense(n_class, activation='softmax', name='prob')(h)
    z = layers.Dense(proj_dim)(f)
    z = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=-1), name='proj')(z)
    return Model(inputs, [prob, z])


def SupCon_Loss(z, labels, temperature=0.1):
    labels = tf.reshape(labels, [-1, 1])
    mask = tf.cast(tf.equal(labels, tf.transpose(labels)), tf.float32)
    B = tf.shape(z)[0]
    logits_mask = 1.0 - tf.eye(B)
    mask = mask * logits_mask
    logits = tf.matmul(z, z, transpose_b=True) / temperature
    logits = logits - tf.reduce_max(logits, axis=1, keepdims=True)
    exp_logits = tf.exp(logits) * logits_mask
    log_prob = logits - tf.math.log(tf.reduce_sum(exp_logits, axis=1, keepdims=True) + 1e-12)
    pos = tf.reduce_sum(mask, axis=1)
    mean_log_prob_pos = tf.reduce_sum(mask * log_prob, axis=1) / tf.maximum(pos, 1.0)
    return -tf.reduce_mean(tf.boolean_mask(mean_log_prob_pos, pos > 0))


def Model_CL_AMHCA_MGNet(train_data, train_target, test_data, test_target, sol=None, Epoch=20, batch_size=16,
                         lam=0.5):
    if sol is None:
        sol = [128, 0.1, 1]                                 # without optimization (default)
    hidden = int(np.clip(round(sol[0]), 5, 255))
    lr = float(sol[1]) * 1e-2                                # 0.01 - 0.99  ->  1e-4 - 9.9e-3 (Adam step size)
    act = Activation_Functions[int(np.clip(round(sol[2]), 1, 5)) - 1]
    n_class = train_target.shape[1]
    model = cl_amhca_mgnet_model(train_data.shape[1:], n_class, hidden, act)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    cce = tf.keras.losses.CategoricalCrossentropy()

    @tf.function
    def train_step(x, y):
        x = tf.cast(x, tf.float32)
        x = tf.image.random_flip_left_right(x)
        x = tf.image.random_flip_up_down(x)
        with tf.GradientTape() as tape:
            prob, z = model(x, training=True)
            loss = cce(y, prob) + lam * SupCon_Loss(z, tf.argmax(y, axis=1))
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    data = tf.data.Dataset.from_tensor_slices((train_data, train_target.astype(np.float32)))
    data = data.shuffle(len(train_data)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    for ep in range(Epoch):
        Loss = []
        for x, y in data:
            Loss.append(float(train_step(x, y)))
        print('Epoch', ep + 1, '/', Epoch, ' loss :', np.mean(Loss))

    pred = []
    for s in range(0, len(test_data), batch_size):
        prob, _ = model(np.asarray(test_data[s:s + batch_size], dtype=np.float32), training=False)
        pred.append(prob.numpy())
    pred = np.concatenate(pred, axis=0)
    Eval = evaluation(Score_To_OneHot(pred), test_target)
    return Eval, pred
