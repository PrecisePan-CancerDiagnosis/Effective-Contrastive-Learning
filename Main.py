import os
import numpy as np
import cv2 as cv
from numpy import matlib
from Global_Vars import Global_Vars
from Image_Results import *
from Objective_Function import objfun_Cls
from COA import COA
from Plot_Results import *
from RBMO import RBMO
from KMA import KMA
from LMO import LMO
from MLMO import MLMO
from Model_Unet import Model_Unet
from Model_UnetPlusPlus import Model_UnetPlusPlus
from Model_FCN import Model_FCN
from Model_DenseUnet import Model_DenseUnet
from Model_MGA_AST_NUNetPP_DS import Model_MGA_AST_NUNetPP_DS
from Model_M_MNet import Model_M_MNet
from Model_XGBoost import Model_XGBoost
from Model_DCNN import Model_DCNN
from Model_CL_AMHCA_MGNet import Model_CL_AMHCA_MGNet

# Read Dataset
an = 0
if an == 1:
    Images = []
    GT = []
    Target =[]
    dir = os.listdir('./Dataset/')
    for n in range(len(dir)):
        sub_dir = os.listdir('./Dataset/' + dir[n])
        for i in range(len(sub_dir)):
            if os.path.basename(sub_dir[i]) == 'images':
                filename = os.listdir('./Dataset/' + dir[n] + '/' + sub_dir[i])
                for j in range(len(filename)):
                    img = cv.imread('./Dataset/' + dir[n] + '/' + sub_dir[i] + '/' + filename[j])
                    img = cv.resize(img, (512, 512))
                    img = np.uint8(img)
                    tar = int(filename[j][0])
                    Target.append(tar)
                    Images.append(img)
            else:
                filename = os.listdir('./Dataset/' + dir[n] + '/' + sub_dir[i])
                for j in range(len(filename)):
                    img = cv.imread('./Dataset/' + dir[n] + '/' + sub_dir[i] + '/' + filename[j])
                    img = cv.resize(img, (512, 512))
                    img = np.uint8(img)
                    GT.append(img)
    uniq = np.unique(Target)
    Tar = np.asarray(Target)
    target = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        target[index[0], uni] = 1
    np.save('GT.npy', GT)
    np.save('Images.npy', Images)
    np.save('Target.npy', target)


# Segmentation
an = 0
if an == 1:
    Image = np.load('Images.npy', allow_pickle=True)
    GT = np.load('GT.npy', allow_pickle=True)
    Eval = np.zeros((5, 16))
    Eval[0, :], Seg_Img_1 = Model_Unet(Image, GT)
    Eval[1, :], Seg_Img_2 = Model_UnetPlusPlus(Image, GT)
    Eval[2, :], Seg_Img_3 = Model_FCN(Image, GT)
    Eval[3, :], Seg_Img_4 = Model_DenseUnet(Image, GT)
    Eval[4, :], Seg_Img_5 = Model_MGA_AST_NUNetPP_DS(Image, GT)
    np.save('Method1.npy', Seg_Img_1)
    np.save('Method2.npy', Seg_Img_2)
    np.save('Method3.npy', Seg_Img_3)
    np.save('Proposed.npy', Seg_Img_5)
    np.save('Evaluate_Seg_all.npy', Eval)


# Optimization for Classification
an = 0
if an == 1:
    Feat = np.load('Proposed.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    Global_Vars.Feat = Feat
    Global_Vars.Target = Target
    Npop = 10
    Chlen = 3
    xmin = matlib.repmat([5, 0.01, 1], Npop, 1)
    xmax = matlib.repmat([255, 0.99, 5], Npop, 1)
    fname = objfun_Cls
    initsol = np.zeros((Npop, Chlen))
    for p1 in range(initsol.shape[0]):
        for p2 in range(initsol.shape[1]):
            initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
    Max_iter = 50

    print("COA...")
    [bestfit1, fitness1, bestsol1, time1] = COA(initsol, fname, xmin, xmax, Max_iter)  # COA

    print("RBMO...")
    [bestfit2, fitness2, bestsol2, time2] = RBMO(initsol, fname, xmin, xmax, Max_iter)  # RBMO

    print("KMA...")
    [bestfit3, fitness3, bestsol3, time3] = KMA(initsol, fname, xmin, xmax, Max_iter)  # KMA

    print("LMO...")
    [bestfit4, fitness4, bestsol4, time4] = LMO(initsol, fname, xmin, xmax, Max_iter)  # LMO

    print("M-LMO...")
    [bestfit5, fitness5, bestsol5, time5] = MLMO(initsol, fname, xmin, xmax, Max_iter)  # M-LMO

    BestSol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
    Fitness = [fitness1, fitness2, fitness3, fitness4, fitness5]
    Time = [time1, time2, time3, time4, time5]
    np.save('BestSol.npy', BestSol)
    np.save('Fitness.npy', Fitness)


# Classification (K-Fold)
an = 0
if an == 1:
    Feat = np.load('Proposed.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    BestSol = np.load('BestSol.npy', allow_pickle=True)
    EVAL = []
    learning_per = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    for act in range(len(learning_per)):
        learnperc = round(Feat.shape[0] * learning_per[act])  # Split Training and Testing Datas
        Train_Data = Feat[:learnperc, :]
        Train_Target = Target[:learnperc, :]
        Test_Data = Feat[learnperc:, :]
        Test_Target = Target[learnperc:, :]
        Eval = np.zeros((10, 25))
        for i in range(5):
            sol = BestSol[i, :]
            Eval[i, :], pred = Model_CL_AMHCA_MGNet(Train_Data, Train_Target, Test_Data, Test_Target, sol)

        Eval[5, :], pred1 = Model_M_MNet(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[6, :], pred2 = Model_XGBoost(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[7, :], pred3 = Model_DCNN(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[8, :], pred4 = Model_CL_AMHCA_MGNet(Train_Data, Train_Target, Test_Data, Test_Target)
        Eval[9, :] = Eval[4, :]
        EVAL.append(Eval)
    np.save('Eval_all.npy', EVAL)


plot_results()
plot_Segmentation_results()
Plot_Convergence()
Plot_ROC_Curve()
Table()
Image_Results()
Sample_Images()