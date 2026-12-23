# =====================================================================================================
#  Multi-Scale Gated Axial-Attention Swin Transformer-based Nested U-Net++ with Deep Supervision
#  (MGA-AST-NUNet++-DS)
#
#  Basic network   : Swin Transformer-based Nested U-Net++
#                    -> encoder stages = patch merging + (W-MSA, SW-MSA) Swin Transformer blocks
#                    -> decoder = U-Net++ nested dense skip pathways
#  Added operation : Multi-Scale Gated Axial-Attention (MGA) on the deeper encoder stages
#                    -> height-axis and width-axis attention with learnable gates (Gated Axial-Attention)
#                       computed at scales 1, 1/2, 1/4 and fused with a gated 1x1 convolution
#  Deep supervision: side outputs from X01, X02, X03, X04 ; final mask = mean of the side outputs
# =====================================================================================================
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from Evaluation_All import net_evaluation
from Seg_Utils import Seg_Sequence, BCE_Dice_Loss, Predict_Mask


# ------------------------------------------ Swin Transformer -----------------------------------------
class SwinBlock(layers.Layer):
    def __init__(self, dim, num_heads, window_size=8, shift_size=0, mlp_ratio=2.0, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=dim // num_heads)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp1 = layers.Dense(int(dim * mlp_ratio), activation='gelu')
        self.mlp2 = layers.Dense(dim)

    def build(self, input_shape):
        H, W = int(input_shape[1]), int(input_shape[2])
        ws = min(self.window_size, H, W)
        self.ws = ws
        self.H, self.W = H, W
        self.nW = (H // ws) * (W // ws)
        if self.shift_size > 0 and ws < min(H, W):
            # attention mask for shifted windows (tokens from different regions must not attend)
            img_mask = np.zeros((1, H, W, 1))
            cnt = 0
            for h in (slice(0, -ws), slice(-ws, -self.shift_size), slice(-self.shift_size, None)):
                for w in (slice(0, -ws), slice(-ws, -self.shift_size), slice(-self.shift_size, None)):
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mw = img_mask.reshape(1, H // ws, ws, W // ws, ws, 1).transpose(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws)
            mask = (mw[:, None, :] == mw[:, :, None])               # True -> attend
            self.attn_mask = tf.constant(mask, dtype=tf.bool)
        else:
            self.shift_size = 0
            self.attn_mask = None
        super().build(input_shape)

    def window_partition(self, x):
        ws, C = self.ws, self.dim
        x = tf.reshape(x, [-1, self.H // ws, ws, self.W // ws, ws, C])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        return tf.reshape(x, [-1, ws * ws, C])

    def window_reverse(self, x):
        ws, C = self.ws, self.dim
        x = tf.reshape(x, [-1, self.H // ws, self.W // ws, ws, ws, C])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        return tf.reshape(x, [-1, self.H, self.W, C])

    def call(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.shift_size > 0:
            x = tf.roll(x, shift=[-self.shift_size, -self.shift_size], axis=[1, 2])
        xw = self.window_partition(x)
        if self.attn_mask is not None:
            B = tf.shape(x)[0]
            mask = tf.tile(self.attn_mask[None], [B, 1, 1, 1])
            mask = tf.reshape(mask, [-1, self.ws * self.ws, self.ws * self.ws])
            xw = self.attn(xw, xw, attention_mask=mask)
        else:
            xw = self.attn(xw, xw)
        x = self.window_reverse(xw)
        if self.shift_size > 0:
            x = tf.roll(x, shift=[self.shift_size, self.shift_size], axis=[1, 2])
        x = shortcut + x
        x = x + self.mlp2(self.mlp1(self.norm2(x)))
        return x


def swin_stage(x, dim, num_heads, window_size=8):
    x = layers.Conv2D(dim, 2, strides=2, padding='same')(x)          # patch merging (down-sampling)
    x = layers.LayerNormalization(epsilon=1e-5)(x)
    x = SwinBlock(dim, num_heads, window_size, shift_size=0)(x)      # W-MSA
    x = SwinBlock(dim, num_heads, window_size, shift_size=window_size // 2)(x)   # SW-MSA
    return x


# ------------------------------------ Multi-Scale Gated Axial-Attention -------------------------------
class GatedAxialAttention(layers.Layer):
    def __init__(self, dim, num_heads=4, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.row_attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(dim // num_heads, 8))
        self.col_attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(dim // num_heads, 8))
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def build(self, input_shape):
        # learnable gates (G_row, G_col) controlling how much the axial attention is trusted
        self.g_row = self.add_weight(name='g_row', shape=(), initializer=tf.keras.initializers.Constant(-1.0))
        self.g_col = self.add_weight(name='g_col', shape=(), initializer=tf.keras.initializers.Constant(-1.0))
        super().build(input_shape)

    def call(self, x):
        B, H, W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        y = self.norm(x)
        # width-axis attention
        r = tf.reshape(y, [B * H, W, self.dim])
        r = tf.reshape(self.row_attn(r, r), [B, H, W, self.dim])
        # height-axis attention
        c = tf.reshape(tf.transpose(y, [0, 2, 1, 3]), [B * W, H, self.dim])
        c = tf.transpose(tf.reshape(self.col_attn(c, c), [B, W, H, self.dim]), [0, 2, 1, 3])
        return x + tf.sigmoid(self.g_row) * r + tf.sigmoid(self.g_col) * c


def multi_scale_gated_axial_attention(x, dim, num_heads=4, scales=(1, 2, 4)):
    branches = []
    for s in scales:
        y = x if s == 1 else layers.AveragePooling2D(s)(x)
        y = GatedAxialAttention(dim, num_heads)(y)
        if s > 1:
            y = layers.UpSampling2D(s, interpolation='bilinear')(y)
        branches.append(y)
    y = layers.Concatenate()(branches)
    y = layers.Conv2D(dim, 1, padding='same')(y)
    gate = layers.Conv2D(dim, 1, padding='same', activation='sigmoid')(x)     # spatial-channel gate
    y = layers.Multiply()([y, gate])
    return layers.Add()([x, y])


# ------------------------------------------ Nested U-Net++ -------------------------------------------
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x


def up(x, filters):
    return layers.Conv2DTranspose(filters, 2, strides=2, padding='same')(x)


def mga_ast_nunetpp_ds_model(input_size=(256, 256, 3), window_size=8):
    f = [32, 64, 128, 256, 512]
    inputs = layers.Input(input_size)

    # Swin Transformer encoder
    x00 = conv_block(inputs, f[0])                                        # H
    x10 = swin_stage(x00, f[1], 2, window_size)                           # H/2
    x20 = swin_stage(x10, f[2], 4, window_size)                           # H/4
    x20 = multi_scale_gated_axial_attention(x20, f[2], 4)
    x30 = swin_stage(x20, f[3], 8, window_size)                           # H/8
    x30 = multi_scale_gated_axial_attention(x30, f[3], 8)
    x40 = swin_stage(x30, f[4], 8, window_size)                           # H/16
    x40 = multi_scale_gated_axial_attention(x40, f[4], 8, scales=(1, 2))

    # Nested dense skip pathways (U-Net++)
    x01 = conv_block(layers.concatenate([x00, up(x10, f[0])]), f[0])
    x11 = conv_block(layers.concatenate([x10, up(x20, f[1])]), f[1])
    x21 = conv_block(layers.concatenate([x20, up(x30, f[2])]), f[2])
    x31 = conv_block(layers.concatenate([x30, up(x40, f[3])]), f[3])

    x02 = conv_block(layers.concatenate([x00, x01, up(x11, f[0])]), f[0])
    x12 = conv_block(layers.concatenate([x10, x11, up(x21, f[1])]), f[1])
    x22 = conv_block(layers.concatenate([x20, x21, up(x31, f[2])]), f[2])

    x03 = conv_block(layers.concatenate([x00, x01, x02, up(x12, f[0])]), f[0])
    x13 = conv_block(layers.concatenate([x10, x11, x12, up(x22, f[1])]), f[1])

    x04 = conv_block(layers.concatenate([x00, x01, x02, x03, up(x13, f[0])]), f[0])

    # Deep supervision
    ds1 = layers.Conv2D(1, 1, activation='sigmoid', name='ds1')(x01)
    ds2 = layers.Conv2D(1, 1, activation='sigmoid', name='ds2')(x02)
    ds3 = layers.Conv2D(1, 1, activation='sigmoid', name='ds3')(x03)
    ds4 = layers.Conv2D(1, 1, activation='sigmoid', name='ds4')(x04)

    model = Model(inputs=[inputs], outputs=[ds1, ds2, ds3, ds4])
    return model


def Model_MGA_AST_NUNetPP_DS(Image, Gt, Test_Image=None, Test_Gt=None, Epoch=10, batch_size=8, All_Image=None):
    """Returns Eval, Segmented_image (Test_Image) ; if All_Image is given the masks of All_Image are also returned"""
    if Test_Image is None:
        Test_Image, Test_Gt = Image, Gt
    model = mga_ast_nunetpp_ds_model(input_size=Image.shape[1:])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=[BCE_Dice_Loss] * 4, loss_weights=[0.25, 0.25, 0.25, 0.25])
    model.fit(Seg_Sequence(Image, Gt, batch_size, n_out=4), epochs=Epoch)
    Segmented_image = Predict_Mask(model, Test_Image, batch_size)
    Eval = net_evaluation(Segmented_image, Test_Gt)
    if All_Image is not None:
        All_Segmented = Predict_Mask(model, All_Image, batch_size)
        return Eval, Segmented_image, All_Segmented
    return Eval, Segmented_image
