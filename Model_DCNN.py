import numpy as np
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

from Evaluation_All import evaluation, Score_To_OneHot


# Reference - 7 : Deep Convolutional Neural Network (DCNN)
def dcnn_model(input_size=(128, 128, 3), n_class=3):
    model = Sequential([
        layers.Input(input_size),
        layers.Rescaling(1. / 255),
        layers.Conv2D(32, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(2),
        layers.Conv2D(256, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(n_class, activation='softmax')
    ])
    return model


def Model_DCNN(train_data, train_target, test_data, test_target, Epoch=20, batch_size=16):
    model = dcnn_model(train_data.shape[1:], train_target.shape[1])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_data, train_target, epochs=Epoch, batch_size=batch_size, verbose=1)
    pred = model.predict(test_data, batch_size=batch_size)
    Eval = evaluation(Score_To_OneHot(pred), test_target)
    return Eval, pred
