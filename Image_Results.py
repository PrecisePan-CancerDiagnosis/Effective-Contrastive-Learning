import numpy as np
import cv2 as cv
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

no_of_Dataset = 1



def Image_Results():
    I = [[35, 40, 45, 50, 30], [14, 1, 2, 7, 10], [1, 2, 3, 4, 5]]
    for n in range(1):
        Images = np.load('Images.npy', allow_pickle=True)[:]
        GT = np.load('GT.npy', allow_pickle=True)[:]
        UNET = np.load('Method1.npy', allow_pickle=True)[:]
        RESUNET = np.load('Method2.npy', allow_pickle=True)[:]
        Mobile = np.load('Method3.npy', allow_pickle=True)[:]
        PROPOSED = np.load('Proposed.npy', allow_pickle=True)[:]
        for i in range(len(I[n])):
            plt.suptitle("Dataset - " + str(n + 1))
            plt.subplot(2, 3, 1)
            plt.title('Original')
            plt.imshow(Images[I[n][i]])
            plt.subplot(2, 3, 2)
            plt.title('GroundTruth')
            plt.imshow(GT[I[n][i]])
            plt.subplot(2, 3, 3)
            plt.title('Ref 1')
            plt.imshow(UNET[I[n][i]])
            plt.subplot(2, 3, 4)
            plt.title('Ref 2')
            plt.imshow(RESUNET[I[n][i]])
            plt.subplot(2, 3, 5)
            plt.title('Ref 3')
            plt.imshow(Mobile[I[n][i]])
            plt.subplot(2, 3, 6)
            plt.title('PROPOSED')
            plt.imshow(PROPOSED[I[n][i]])
            plt.tight_layout()
            plt.show()
            # cv.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " Original -"+str(i+1)+".png", Images[I[n][i]])
            # cv.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " Groundtruth -"+str(i+1)+".png", GT[I[n][i]])
            # cv.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " Method1 -"+str(i+1)+".png", UNET[I[n][i]])
            # cv.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " Method2 -"+str(i+1)+".png", RESUNET[I[n][i]])
            # cv.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " Method3 -"+str(i+1)+".png", Mobile[I[n][i]])
            # # cv2.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " DDCA-Med SA -"+str(i+1)+".png", PROPOSED[I[n][i]])
            # cv.imwrite("./Results/Image Results/Dataset -"+str(n+1)+ " Proposed -"+str(i+1)+".png", PROPOSED[I[n][i]])



def Sample_Images():
    Dataset = ['Dataset 1']
    for n in range(no_of_Dataset):
        Orig = np.load('Images.npy', allow_pickle=True)
        ind = [1000, 1050, 1100, 1150, 1400, 1450 ]
        fig, ax = plt.subplots(2, 3)
        plt.suptitle("Sample Images from  " + Dataset[n])
        plt.subplot(2, 3, 1)
        plt.title('Image-1')
        plt.imshow(Orig[ind[0]])
        plt.subplot(2, 3, 2)
        plt.title('Image-2')
        plt.imshow(Orig[ind[1]])
        plt.subplot(2, 3, 3)
        plt.title('Image-3')
        plt.imshow(Orig[ind[2]])
        plt.subplot(2, 3, 4)
        plt.title('Image-4')
        plt.imshow(Orig[ind[3]])
        plt.subplot(2, 3, 5)
        plt.title('Image-5')
        plt.imshow(Orig[ind[4]])
        plt.subplot(2, 3, 6)
        plt.title('Image-6')
        plt.imshow(Orig[ind[5]])
        plt.show()
        # cv.imwrite('./Results/Sample_Images/img-' + str(0 + 1) + '.png', Orig[ind[0]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(1 + 1) + '.png', Orig[ind[1]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(2 + 1) + '.png', Orig[ind[2]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(3 + 1) + '.png', Orig[ind[3]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(4 + 1) + '.png', Orig[ind[4]])
        # cv.imwrite('./Resultsts/Sample_Images/img-' + str(5 + 1) + '.png', Orig[ind[5]])


if __name__ == '__main__':
    Image_Results()
    Sample_Images()
