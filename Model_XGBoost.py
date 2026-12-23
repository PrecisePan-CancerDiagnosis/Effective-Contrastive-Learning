import numpy as np
import cv2 as cv
from xgboost import XGBClassifier

from Evaluation_All import evaluation, Score_To_OneHot


# Image -> feature vector (32 x 32 resized pixels + 32 bin colour histogram per channel)
def Image_Features(Images, size=32):
    Feat = []
    for img in Images:
        img = np.uint8(img)
        small = cv.resize(img, (size, size)).astype(np.float32).ravel() / 255.0
        hist = np.concatenate([cv.calcHist([img], [c], None, [32], [0, 256]).ravel() for c in range(3)])
        hist = hist / (hist.sum() + 1e-12)
        Feat.append(np.concatenate([small, hist]))
    return np.asarray(Feat, dtype=np.float32)


# Reference - 6 : XGBoost classifier
def Model_XGBoost(train_data, train_target, test_data, test_target, n_estimators=200):
    if train_data.ndim > 2:
        train_data = Image_Features(train_data)
        test_data = Image_Features(test_data)
    model = XGBClassifier(n_estimators=n_estimators, max_depth=6, learning_rate=0.1, objective='multi:softprob',
                          eval_metric='mlogloss', tree_method='hist')
    model.fit(train_data, np.argmax(train_target, axis=1))
    pred = model.predict_proba(test_data)
    Eval = evaluation(Score_To_OneHot(pred), test_target)
    return Eval, pred
