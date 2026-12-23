from tensorflow.keras.layers import Input, Conv2D, AveragePooling2D, Conv2DTranspose, concatenate, \
    BatchNormalization, Activation
from tensorflow.keras.models import Model

from Evaluation_All import net_evaluation
from Seg_Utils import Seg_Sequence, BCE_Dice_Loss, Predict_Mask


def dense_block(x, n_layers=4, growth=16):
    for _ in range(n_layers):
        y = BatchNormalization()(x)
        y = Activation('relu')(y)
        y = Conv2D(4 * growth, 1, padding='same')(y)            # bottleneck
        y = BatchNormalization()(y)
        y = Activation('relu')(y)
        y = Conv2D(growth, 3, padding='same')(y)
        x = concatenate([x, y])
    return x


def transition_down(x, filters):
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, 1, padding='same')(x)
    return AveragePooling2D(2)(x)


def decoder_block(x, skip, filters):
    x = Conv2DTranspose(filters, 2, strides=2, padding='same')(x)
    x = concatenate([x, skip])
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


def denseunet_model(input_size=(256, 256, 3)):
    inputs = Input(input_size)
    x = Conv2D(32, 3, padding='same')(inputs)

    d1 = dense_block(x, 4, 16)                       # 256
    d2 = dense_block(transition_down(d1, 64), 4, 16)     # 128
    d3 = dense_block(transition_down(d2, 128), 4, 16)    # 64
    d4 = dense_block(transition_down(d3, 192), 4, 16)    # 32
    bn = dense_block(transition_down(d4, 256), 6, 32)    # 16

    u4 = decoder_block(bn, d4, 256)
    u3 = decoder_block(u4, d3, 128)
    u2 = decoder_block(u3, d2, 64)
    u1 = decoder_block(u2, d1, 32)

    outputs = Conv2D(1, 1, activation='sigmoid')(u1)
    model = Model(inputs=[inputs], outputs=[outputs])
    return model


def Model_DenseUnet(Image, Gt, Test_Image=None, Test_Gt=None, Epoch=10, batch_size=8):
    if Test_Image is None:
        Test_Image, Test_Gt = Image, Gt
    model = denseunet_model(input_size=Image.shape[1:])
    model.compile(optimizer='adam', loss=BCE_Dice_Loss, metrics=['accuracy'])
    model.fit(Seg_Sequence(Image, Gt, batch_size), epochs=Epoch)
    Segmented_image = Predict_Mask(model, Test_Image, batch_size)
    Eval = net_evaluation(Segmented_image, Test_Gt)
    return Eval, Segmented_image
