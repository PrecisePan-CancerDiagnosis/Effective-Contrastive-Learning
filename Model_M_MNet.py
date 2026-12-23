import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from Evaluation_All import evaluation, Score_To_OneHot


# Reference - 2 : Modified MobileNet (M-MNet) - MobileNetV2 backbone + new classification head
def m_mnet_model(input_size=(128, 128, 3), n_class=3):
    inputs = layers.Input(input_size)
    x = layers.Rescaling(1. / 255)(inputs)
    base = tf.keras.applications.MobileNetV2(input_shape=input_size, include_top=False, weights=None, alpha=0.5)
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_class, activation='softmax')(x)
    return Model(inputs, outputs)


def Model_M_MNet(train_data, train_target, test_data, test_target, Epoch=20, batch_size=16):
    model = m_mnet_model(train_data.shape[1:], train_target.shape[1])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_data, train_target, epochs=Epoch, batch_size=batch_size, verbose=1)
    pred = model.predict(test_data, batch_size=batch_size)
    Eval = evaluation(Score_To_OneHot(pred), test_target)
    return Eval, pred
