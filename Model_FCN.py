from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, Add, Dropout, Activation
from tensorflow.keras.models import Model

from Evaluation_All import net_evaluation
from Seg_Utils import Seg_Sequence, BCE_Dice_Loss, Predict_Mask


# FCN-8s (VGG-16 style encoder)
def fcn_model(input_size=(256, 256, 3)):
    inputs = Input(input_size)

    x = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    x = Conv2D(64, 3, activation='relu', padding='same')(x)
    p1 = MaxPooling2D(2)(x)                                      # 1/2

    x = Conv2D(128, 3, activation='relu', padding='same')(p1)
    x = Conv2D(128, 3, activation='relu', padding='same')(x)
    p2 = MaxPooling2D(2)(x)                                      # 1/4

    x = Conv2D(256, 3, activation='relu', padding='same')(p2)
    x = Conv2D(256, 3, activation='relu', padding='same')(x)
    x = Conv2D(256, 3, activation='relu', padding='same')(x)
    p3 = MaxPooling2D(2)(x)                                      # 1/8

    x = Conv2D(512, 3, activation='relu', padding='same')(p3)
    x = Conv2D(512, 3, activation='relu', padding='same')(x)
    x = Conv2D(512, 3, activation='relu', padding='same')(x)
    p4 = MaxPooling2D(2)(x)                                      # 1/16

    x = Conv2D(512, 3, activation='relu', padding='same')(p4)
    x = Conv2D(512, 3, activation='relu', padding='same')(x)
    x = Conv2D(512, 3, activation='relu', padding='same')(x)
    p5 = MaxPooling2D(2)(x)                                      # 1/32

    # Fully convolutional layers (fc6, fc7)
    f6 = Conv2D(1024, 7, activation='relu', padding='same')(p5)
    f6 = Dropout(0.5)(f6)
    f7 = Conv2D(1024, 1, activation='relu', padding='same')(f6)
    f7 = Dropout(0.5)(f7)
    score5 = Conv2D(1, 1, padding='same')(f7)

    # Skip fusion (FCN-8s)
    up5 = Conv2DTranspose(1, 4, strides=2, padding='same')(score5)          # 1/16
    score4 = Conv2D(1, 1, padding='same')(p4)
    fuse4 = Add()([up5, score4])
    up4 = Conv2DTranspose(1, 4, strides=2, padding='same')(fuse4)           # 1/8
    score3 = Conv2D(1, 1, padding='same')(p3)
    fuse3 = Add()([up4, score3])
    up3 = Conv2DTranspose(1, 16, strides=8, padding='same')(fuse3)          # 1/1
    outputs = Activation('sigmoid')(up3)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model


def Model_FCN(Image, Gt, Test_Image=None, Test_Gt=None, Epoch=10, batch_size=8):
    if Test_Image is None:
        Test_Image, Test_Gt = Image, Gt
    model = fcn_model(input_size=Image.shape[1:])
    model.compile(optimizer='adam', loss=BCE_Dice_Loss, metrics=['accuracy'])
    model.fit(Seg_Sequence(Image, Gt, batch_size), epochs=Epoch)
    Segmented_image = Predict_Mask(model, Test_Image, batch_size)
    Eval = net_evaluation(Segmented_image, Test_Gt)
    return Eval, Segmented_image
