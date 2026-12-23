import math
import numpy as np


# Segmentation evaluation (same output order as Evaluation.net_evaluation)
# [tp, tn, fp, fn, Dice, Jaccard(IoU), Accuracy, Sensitivity, Specificity, Precision, FPR, FNR, NPV, FDR, F1, MCC]
def net_evaluation(sp, act):
    p = np.asarray(sp).astype(bool).ravel()
    a = np.asarray(act).astype(bool).ravel()
    tp = float(np.sum(a & p))
    tn = float(np.sum(~a & ~p))
    fp = float(np.sum(~a & p))
    fn = float(np.sum(a & ~p))
    e = 1e-12
    Dice = (2 * tp) / ((2 * tp) + fp + fn + e)
    Jaccard = tp / (tp + fp + fn + e)
    accuracy = (tp + tn) / (tp + tn + fp + fn + e)
    sensitivity = tp / (tp + fn + e)
    specificity = tn / (tn + fp + e)
    precision = tp / (tp + fp + e)
    FPR = fp / (fp + tn + e)
    FNR = fn / (tp + fn + e)
    NPV = tn / (tn + fn + e)
    FDR = fp / (tp + fp + e)
    F1_score = (2 * tp) / (2 * tp + fp + fn + e)
    MCC = ((tp * tn) - (fp * fn)) / (math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + e)
    EVAL = [tp, tn, fp, fn, Dice, Jaccard, accuracy, sensitivity, specificity, precision, FPR, FNR, NPV, FDR,
            F1_score, MCC]
    return EVAL


# Per image segmentation evaluation -> (No of images, 16)
def net_evaluation_per_image(sp, act):
    return np.asarray([net_evaluation(sp[i], act[i]) for i in range(len(act))])


# Classification evaluation (one-hot predicted vs one-hot actual) -> 25 values
# [tp, tn, fp, fn, Accuracy, Sensitivity, Specificity, Precision, FPR, FNR, NPV, FDR, F1 Score, MCC,
#  FOR, PT, CSI, BA, FM, BM, MK, LR+, LR-, DOR, Prevalence]
def evaluation(sp, act):
    p = np.asarray(sp).astype(bool).ravel()
    a = np.asarray(act).astype(bool).ravel()
    tp = float(np.sum(a & p))
    tn = float(np.sum(~a & ~p))
    fp = float(np.sum(~a & p))
    fn = float(np.sum(a & ~p))
    e = 1e-12
    accuracy = (tp + tn) / (tp + tn + fp + fn + e)
    sensitivity = tp / (tp + fn + e)
    specificity = tn / (tn + fp + e)
    precision = tp / (tp + fp + e)
    FPR = fp / (fp + tn + e)
    FNR = fn / (tp + fn + e)
    NPV = tn / (tn + fn + e)
    FDR = fp / (tp + fp + e)
    F1_score = (2 * tp) / (2 * tp + fp + fn + e)
    MCC = ((tp * tn) - (fp * fn)) / (math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + e)
    FOR = fn / (fn + tn + e)
    PT = (math.sqrt(sensitivity * FPR) - FPR) / (sensitivity - FPR + e)
    CSI = tp / (tp + fn + fp + e)
    BA = (sensitivity + specificity) / 2
    FM = math.sqrt(precision * sensitivity)
    BM = sensitivity + specificity - 1
    MK = precision + NPV - 1
    LR_plus = sensitivity / (FPR + e)
    LR_minus = FNR / (specificity + e)
    DOR = LR_plus / (LR_minus + e)
    Prevalence = (tp + fn) / (tp + tn + fp + fn + e)
    EVAL = [tp, tn, fp, fn, accuracy, sensitivity, specificity, precision, FPR, FNR, NPV, FDR, F1_score, MCC,
            FOR, PT, CSI, BA, FM, BM, MK, LR_plus, LR_minus, DOR, Prevalence]
    return EVAL


# Score (softmax output) -> one-hot prediction
def Score_To_OneHot(score):
    score = np.asarray(score)
    pred = np.zeros(score.shape, dtype=int)
    pred[np.arange(score.shape[0]), np.argmax(score, axis=1)] = 1
    return pred
