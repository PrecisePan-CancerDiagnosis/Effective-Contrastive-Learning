from itertools import cycle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from prettytable import PrettyTable
from sklearn.metrics import roc_curve, roc_auc_score


def plot_results():
    matplotlib.use('TkAgg')
    eval = np.load('Eval_all.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1-Score', 'MCC']
    Graph_Term = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    Algorithm = ['TERMS','COA-CL-AMCAMGNet', 'RBMO-CL-AMCAMGNet', 'KMA-CL-AMCAMGNet', 'LMO-CL-AMCAMGNet', 'RLMO-CL-AMCAMGNet']
    Classifier = ['TERMS','M-MNet', 'XGBoost', 'DCNN', 'CL-MHCA-MGNet', 'RLMO-CL-AMCAMGNet']

    learnper = [35, 45, 55, 65, 75, 85]
    for i in range(eval.shape[0]):
        for j in range(len(Graph_Term)):
            Graph = np.zeros(eval.shape[1:3])
            for k in range(eval.shape[1]):
                for l in range(eval.shape[2]):
                    if j == 9:
                        Graph[k, l] = eval[i, k, l, Graph_Term[j] + 4]
                    else:
                        Graph[k, l] = eval[i, k, l, Graph_Term[j] + 4] * 100

            fig = plt.figure()
            ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
            X = np.arange(6)
            ax.bar(X + 0.00, Graph[:, 0], color='orange', width=0.15, label=Algorithm[1])
            ax.bar(X + 0.15, Graph[:, 1], color='pink', width=0.15, label=Algorithm[2])
            ax.bar(X + 0.30, Graph[:, 2], color='c', width=0.15, label=Algorithm[3])
            ax.bar(X + 0.45, Graph[:, 3], color='b', width=0.15, label=Algorithm[4])
            ax.bar(X + 0.60, Graph[:, 4], color='k', width=0.15, label=Algorithm[5])
            plt.xticks(X + 0.15, ('35', '45', '55', '65', '75', '85'))
            plt.xlabel('Learning Percentage (%)')
            plt.ylabel(Terms[Graph_Term[j]])
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13),
                       ncol=3, fancybox=True, shadow=True)
            path1 = "./Results/Dataset_%s_%s_alg.png" % (i + 1, Terms[Graph_Term[j]])
            plt.savefig(path1)
            plt.show()

            fig = plt.figure()
            ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
            X = np.arange(6)
            ax.bar(X + 0.00, Graph[:, 5], color='m', width=0.15, label=Classifier[1])
            ax.bar(X + 0.15, Graph[:, 6], color='y', width=0.15, label=Classifier[2])
            ax.bar(X + 0.30, Graph[:, 7], color='c', width=0.15, label=Classifier[3])
            ax.bar(X + 0.45, Graph[:, 8], color='g', width=0.15, label=Classifier[4])
            ax.bar(X + 0.60, Graph[:, 4], color='k', width=0.15, label=Classifier[5])
            plt.xticks(X + 0.15, ('35', '45', '55', '65', '75', '85'))
            plt.xlabel('Learning Percentage (%)')
            plt.ylabel(Terms[Graph_Term[j]])
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13),
                       ncol=3, fancybox=True, shadow=True)
            path1 = "./Results/Dataset_%s_%s_cls.png" % (i + 1, Terms[Graph_Term[j]])
            plt.savefig(path1)
            plt.show()


def plot_Segmentation_results():
    Eval_all = np.load('Eval_all_Segmentation.npy', allow_pickle=True)
    for n in range(1):
        Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD', 'VARIANCE']
        Terms = ['Dice Coefficient', 'Jaccard', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
                 'NPV',
                 'FDR', 'F1-Score', 'MCC']

        value_all = Eval_all[n]

        stats = np.zeros((value_all[0].shape[1] - 4, value_all.shape[0] + 4, 4))
        for i in range(4, value_all[0].shape[1] - 7):
            for j in range(value_all.shape[0] + 4):
                if j < value_all.shape[0]:
                    stats[i, j, 0] = np.max(value_all[j][:, i])
                    stats[i, j, 1] = np.min(value_all[j][:, i])
                    stats[i, j, 2] = np.mean(value_all[j][:, i])
                    stats[i, j, 3] = np.median(value_all[j][:, i])
                    # stats[i, j, 4] = np.std(value_all[j][:, i])

            X = np.arange(stats.shape[2])

            fig = plt.figure()
            ax = fig.add_axes([0.1, 0.1, 0.82, 0.82])
            ax.bar(X + 0.00, stats[i, 0, :], color=[0.5, 0.5, 0], width=0.15, label="Unet")
            ax.bar(X + 0.15, stats[i, 1, :], color='orange', width=0.15, label="Unet++")
            ax.bar(X + 0.30, stats[i, 2, :], color=[0, 0.5, 0.5], width=0.15, label="FCN")
            ax.bar(X + 0.45, stats[i, 3, :], color='c', width=0.15, label="NUNet++")
            ax.bar(X + 0.60, stats[i, 4, :], color='k', width=0.15, label="MGAAST-NUNet++-DS")
            plt.xticks(X + 0.20, ('BEST', 'WORST', 'MEAN', 'MEDIAN'))
            plt.xlabel('Statisticsal Analysis')
            plt.ylabel(Terms[i - 4])
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.09),
                       ncol=3, fontsize=9, fancybox=True, shadow=True)
            # plt.legend(loc=10)
            # plt.ylim([70, 100])
            path1 = "./Results/Dataset_%s_%s_alg-segmentation.png" % (str(n + 1), Terms[i - 4])
            plt.savefig(path1)
            plt.show()

def Statistical(val):
    out = np.zeros((5))
    out[0] = max(val)
    out[1] = min(val)
    out[2] = np.mean(val)
    out[3] = np.median(val)
    out[4] = np.std(val)
    return out


def Plot_Convergence():
    Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Algorithm = ['COA-CL-AMCAMGNet', 'RBMO-CL-AMCAMGNet', 'KMA-CL-AMCAMGNet', 'LMO-CL-AMCAMGNet', 'RLMO-CL-AMCAMGNet']
    for i in range(1):
        conv = np.load('Fitness.npy', allow_pickle=True)[i]

        Value = np.zeros((conv.shape[0], 5))
        for j in range(conv.shape[0]):
            Value[j, 0] = np.min(conv[j, :])
            Value[j, 1] = np.max(conv[j, :])
            Value[j, 2] = np.mean(conv[j, :])
            Value[j, 3] = np.median(conv[j, :])
            Value[j, 4] = np.std(conv[j, :])

        Table = PrettyTable()
        Table.add_column("ALGORITHMS", Statistics)
        for j in range(len(Algorithm)):
            Table.add_column(Algorithm[j], Value[j, :])
        print('-------------------------------------------------- Dataset-' + str(i + 1) + ' Statistical Analysis ',
              ' --------------------------------------------------')
        print(Table)

        iteration = np.arange(conv.shape[1])
        plt.plot(iteration, conv[0, :], color='r', linewidth=3, marker='>', markerfacecolor='blue', markersize=4,
                 label=Algorithm[0])
        plt.plot(iteration, conv[1, :], color='#ef4026', linewidth=3, marker='>', markerfacecolor='red', markersize=6,
                 label=Algorithm[1])
        plt.plot(iteration, conv[2, :], color='c', linewidth=3, marker='>', markerfacecolor='green', markersize=6,
                 label=Algorithm[2])
        plt.plot(iteration, conv[3, :], color='#ff0490', linewidth=3, marker='>', markerfacecolor='yellow',
                 markersize=6,
                 label=Algorithm[3])
        plt.plot(iteration, conv[4, :], color='k', linewidth=3, marker='>', markerfacecolor='cyan', markersize=6,
                 label=Algorithm[4])
        plt.xlabel('No. of Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        path1 = "./Results/conv-" + str(i + 1) + ".jpg"
        plt.savefig(path1)
        plt.show()


def Plot_ROC_Curve():
    cls = ['M-MNet', 'XGBoost', 'DCNN', 'CL-MHCA-MGNet', 'RLMO-CL-AMCAMGNet']
    for a in range(1):  # For 2 Datasets
        Actual = np.load('Target.npy', allow_pickle=True).astype('float64')
        lenper = round(Actual.shape[0] * 0.75)
        # Actual = Actual[lenper:, :]
        fig = plt.figure()
        fig.canvas.manager.set_window_title('Dataset - ' + str(a + 1) + ' - ROC Curve')
        colors = cycle(["blue", "darkorange", "limegreen", "deeppink", "black"])
        for i, color in zip(range(len(cls)), colors):  # For all classifiers
            Predicted = np.load('Y_Score.npy', allow_pickle=True)[i].astype('float64')
            false_positive_rate, true_positive_rate, _ = roc_curve(Actual.ravel(), Predicted.ravel())
            roc_auc = roc_auc_score(Actual.ravel(), Predicted.ravel())
            roc_auc = roc_auc * 100

            plt.plot(
                false_positive_rate,
                true_positive_rate,
                color=color,
                lw=2,
                label=f'{cls[i]} (AUC = {roc_auc:.2f} %)',
            )

        plt.plot([0, 1], [0, 1], "k--", lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.title('Accuracy')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path = "./Results/ROC_%s.png" % (a + 1)
        plt.savefig(path)
        plt.show()


def Table():
    eval = np.load('Evaluate_all.npy', allow_pickle=True)
    Algorithm = ['TERMS/Attention', 'COA-CL-AMCAMGNet', 'RBMO-CL-AMCAMGNet', 'KMA-CL-AMCAMGNet', 'LMO-CL-AMCAMGNet', 'RLMO-CL-AMCAMGNet']
    Classifier = ['TERMS/Attention', 'M-MNet', 'XGBoost', 'DCNN', 'CL-MHCA-MGNet', 'RLMO-CL-AMCAMGNet']
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 Score',
             'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM', 'BM', 'MK', 'LR+', 'LR-', 'DOR', 'Prevalence']
    Table_Terms = [0, 1, 3, 4, 6, 9, 12, 13, 18]
    table_terms = [Terms[i] for i in Table_Terms]
    Loss = ['self Attention', 'Spatial Attention', 'Temporal Attention', 'Coordinate Attention', 'Multi head Cross Attention']
    for i in range(eval.shape[0]):
        for k in range(len(Table_Terms)):
            value = eval[i, :, :, 4:]

            Table = PrettyTable()
            Table.add_column(Algorithm[0], Loss)
            for j in range(len(Algorithm) - 1):
                Table.add_column(Algorithm[j + 1], value[:, j, k])
            print('------------------------------- Dataset- ', i + 1, table_terms[k], '  Algorithm Comparison',
                  '---------------------------------------')
            print(Table)

            Table = PrettyTable()
            Table.add_column(Classifier[0], Loss)
            for j in range(len(Classifier) - 1):
                Table.add_column(Classifier[j + 1], value[:, len(Algorithm) + j - 1, k])
            print('------------------------------- Dataset- ', i + 1, table_terms[k], '  Classifier Comparison',
                  '---------------------------------------')
            print(Table)

if __name__ == '__main__':
    plot_results()
    plot_Segmentation_results()
    Plot_Convergence()
    Plot_ROC_Curve()
    Table()
