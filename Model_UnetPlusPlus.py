from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, BatchNormalization, \
    Activation
from tensorflow.keras.models import Model

from Evaluation_All import net_evaluation
from Seg_Utils import Seg_Sequence, BCE_Dice_Loss, Predict_Mask


def conv_block(x, filters):
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


def unetplusplus_model(input_size=(256, 256, 3)):
    f = [32, 64, 128, 256, 512]
    inputs = Input(input_size)

    # Encoder (backbone)
    x00 = conv_block(inputs, f[0])
    x10 = conv_block(MaxPooling2D(2)(x00), f[1])
    x20 = conv_block(MaxPooling2D(2)(x10), f[2])
    x30 = conv_block(MaxPooling2D(2)(x20), f[3])
    x40 = conv_block(MaxPooling2D(2)(x30), f[4])

    # Nested dense skip pathways
    x01 = conv_block(concatenate([x00, Conv2DTranspose(f[0], 2, strides=2, padding='same')(x10)]), f[0])
    x11 = conv_block(concatenate([x10, Conv2DTranspose(f[1], 2, strides=2, padding='same')(x20)]), f[1])
    x21 = conv_block(concatenate([x20, Conv2DTranspose(f[2], 2, strides=2, padding='same')(x30)]), f[2])
    x31 = conv_block(concatenate([x30, Conv2DTranspose(f[3], 2, strides=2, padding='same')(x40)]), f[3])

    x02 = conv_block(concatenate([x00, x01, Conv2DTranspose(f[0], 2, strides=2, padding='same')(x11)]), f[0])
    x12 = conv_block(concatenate([x10, x11, Conv2DTranspose(f[1], 2, strides=2, padding='same')(x21)]), f[1])
    x22 = conv_block(concatenate([x20, x21, Conv2DTranspose(f[2], 2, strides=2, padding='same')(x31)]), f[2])

    x03 = conv_block(concatenate([x00, x01, x02, Conv2DTranspose(f[0], 2, strides=2, padding='same')(x12)]), f[0])
    x13 = conv_block(concatenate([x10, x11, x12, Conv2DTranspose(f[1], 2, strides=2, padding='same')(x22)]), f[1])

    x04 = conv_block(concatenate([x00, x01, x02, x03, Conv2DTranspose(f[0], 2, strides=2, padding='same')(x13)]),
                     f[0])

    outputs = Conv2D(1, 1, activation='sigmoid')(x04)
    model = Model(inputs=[inputs], outputs=[outputs])
    return model


def Model_UnetPlusPlus(Image, Gt, Test_Image=None, Test_Gt=None, Epoch=10, batch_size=8):
    if Test_Image is None:
        Test_Image, Test_Gt = Image, Gt
    model = unetplusplus_model(input_size=Image.shape[1:])
    model.compile(optimizer='adam', loss=BCE_Dice_Loss, metrics=['accuracy'])
    model.fit(Seg_Sequence(Image, Gt, batch_size), epochs=Epoch)
    Segmented_image = Predict_Mask(model, Test_Image, batch_size)
    Eval = net_evaluation(Segmented_image, Test_Gt)
    return Eval, Segmented_image
