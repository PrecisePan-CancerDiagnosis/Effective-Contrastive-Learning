import numpy as np
import tensorflow as tf


# Batch generator: images are kept as uint8 and converted batch-wise (keeps RAM low for 7,901 images)
class Seg_Sequence(tf.keras.utils.Sequence):
    def __init__(self, Image, Gt=None, batch_size=8, n_out=1, shuffle=True):
        super().__init__()
        self.Image = Image
        self.Gt = Gt
        self.batch_size = batch_size
        self.n_out = n_out
        self.shuffle = shuffle and Gt is not None
        self.index = np.arange(len(Image))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.Image) / self.batch_size))

    def __getitem__(self, i):
        idx = np.sort(self.index[i * self.batch_size:(i + 1) * self.batch_size])
        X = np.asarray(self.Image[idx], dtype=np.float32) / 255.0
        if self.Gt is None:
            return X
        Y = np.asarray(self.Gt[idx], dtype=np.float32)
        if Y.ndim == 3:
            Y = Y[..., None]
        Y = (Y > 0).astype(np.float32)
        if self.n_out > 1:
            return X, tuple([Y] * self.n_out)
        return X, Y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.index)


def Dice_Loss(y_true, y_pred, smooth=1.0):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true * y_pred)
    return 1 - (2 * inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)


def BCE_Dice_Loss(y_true, y_pred):
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred)) + Dice_Loss(y_true, y_pred)


# Predict in batches -> binary mask (N, H, W) uint8 ; works for single and deep-supervision (list) outputs
def Predict_Mask(model, Image, batch_size=8):
    Seg = np.zeros((len(Image),) + tuple(Image.shape[1:3]), dtype=np.uint8)
    seq = Seg_Sequence(Image, None, batch_size=batch_size, shuffle=False)
    for i in range(len(seq)):
        pred = model.predict_on_batch(seq[i])
        if isinstance(pred, (list, tuple)):
            pred = np.mean(np.stack([np.asarray(p) for p in pred], axis=0), axis=0)
        pred = np.asarray(pred)[..., 0]
        Seg[i * batch_size:i * batch_size + len(pred)] = np.uint8(pred > 0.5)
    return Seg
