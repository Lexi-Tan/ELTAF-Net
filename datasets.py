# 处理HSI和LiDAR数据，高光谱数据使用PCA进行降维，以像素点为中心，切成11*11的块

import os
import random
import numpy as np
import torch
import torch.utils.data as dataf
from scipy.io import loadmat
from sklearn.decomposition import PCA


# seed = 0
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# random.seed(seed)
# np.random.seed(seed)
# os.environ['PYTHONHASHSEED'] = str(seed)


def get_dataset():
    HSI = loadmat('./dataset/Houston2013/HSI.mat')
    LiDAR = loadmat('./dataset/Houston2013/LiDAR.mat')
    TrLabel = loadmat('./dataset/Houston2013/TRLabel.mat')
    TsLabel = loadmat('./dataset/Houston2013/TSLabel.mat')
    gt = loadmat('./dataset/Houston2013/gt.mat')

    TrLabel = TrLabel['TRLabel']
    TsLabel = TsLabel['TSLabel']

    hsi = HSI['HSI']
    hsi = hsi.astype(np.float32)
    lidar = LiDAR['LiDAR']
    lidar = lidar.astype(np.float32)
    m, n, l = hsi.shape
    NC = 20  # PCA后的分类
    patchsize1 = 11
    patchsize2 = 11
    batchsize = 64
    # print(hsi.shape)
    # print(lidar.shape)
    # print(type(hsi))
    # print(type(lidar))

    # 归一化
    for i in range(l):
        minimal = hsi[:, :, i].min()
        maximal = hsi[:, :, i].max()
        hsi[:, :, i] = (hsi[:, :, i] - minimal) / (maximal - minimal)

    minimal = lidar.min()
    maximal = lidar.max()
    Data2 = (lidar - minimal) / (maximal - minimal)

    # PCA降维
    PC = np.reshape(hsi, (m * n, l))
    pca = PCA(n_components=NC, copy=True, whiten=False)
    PC = pca.fit_transform(PC)
    PC = np.reshape(PC, (m, n, NC))

    # 边界插值，下面去边界上的中心像素点需要用到
    temp = PC[:, :, 0]
    pad_width = np.floor(patchsize1 / 2)
    pad_width = np.int_(pad_width)
    temp2 = np.pad(temp, pad_width, 'symmetric')
    [m2, n2] = temp2.shape
    x = np.empty((m2, n2, NC), dtype='float32')

    for i in range(NC):
        temp = PC[:, :, i]
        pad_width = np.floor(patchsize1 / 2)
        pad_width = np.int_(pad_width)
        temp2 = np.pad(temp, pad_width, 'symmetric')
        x[:, :, i] = temp2

    x2 = Data2
    pad_width2 = np.floor(patchsize2 / 2)
    pad_width2 = np.int_(pad_width2)
    temp2 = np.pad(x2, pad_width2, 'symmetric')
    x2 = temp2

    # 构建HSI的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch = np.empty((TrainNum, NC, patchsize1, patchsize1), dtype='float32')
    TrainLabel = np.empty(TrainNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TrainPatch[i, :, :, :] = patch
        patchlabel = TrLabel[ind1[i], ind2[i]]
        TrainLabel[i] = patchlabel

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch = np.empty((TestNum, NC, patchsize1, patchsize1), dtype='float32')
    TestLabel = np.empty(TestNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TestPatch[i, :, :, :] = patch
        patchlabel = TsLabel[ind1[i], ind2[i]]
        TestLabel[i] = patchlabel

    # print('Training size and testing size of HSI are:', TrainPatch.shape, 'and', TestPatch.shape)

    # 构建LiDAR的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch2 = np.empty((TrainNum, 1, patchsize2, patchsize2), dtype='float32')
    TrainLabel2 = np.empty(TrainNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, 1))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (1, patchsize2, patchsize2))
        TrainPatch2[i, :, :, :] = patch
        patchlabel2 = TrLabel[ind1[i], ind2[i]]
        TrainLabel2[i] = patchlabel2

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch2 = np.empty((TestNum, 1, patchsize2, patchsize2), dtype='float32')
    TestLabel2 = np.empty(TestNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, 1))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (1, patchsize2, patchsize2))
        TestPatch2[i, :, :, :] = patch
        patchlabel2 = TsLabel[ind1[i], ind2[i]]
        TestLabel2[i] = patchlabel2


    TestPatch1 = torch.from_numpy(TestPatch)
    TestPatch2 = torch.from_numpy(TestPatch2)
    TestLabel1 = torch.from_numpy(TestLabel) - 1
    TestLabel = TestLabel1.long()

    TrainPatch1 = torch.from_numpy(TrainPatch)
    TrainPatch2 = torch.from_numpy(TrainPatch2)
    TrainLabel1 = torch.from_numpy(TrainLabel) - 1
    TrainLabel = TrainLabel1.long()
    dataset = dataf.TensorDataset(TrainPatch1, TrainPatch2, TrainLabel)
    train_loader = dataf.DataLoader(dataset, batch_size=batchsize, shuffle=True)

    return train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel

# train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = get_dataset()
# print(TestPatch1.shape)

def get_Trento():
    HSI = loadmat('./dataset/Trento/HSI.mat')
    LiDAR = loadmat('./dataset/Trento/LiDAR.mat')
    TrLabel = loadmat('./dataset/Trento/TRLabel.mat')
    TsLabel = loadmat('./dataset/Trento/TSLabel.mat')
    gt = loadmat('./dataset/Trento/gt.mat')

    TrLabel = TrLabel['TRLabel']
    TsLabel = TsLabel['TSLabel']

    hsi = HSI['HSI']
    hsi = hsi.astype(np.float32)
    lidar = LiDAR['LiDAR']
    lidar = lidar.astype(np.float32)
    m, n, l = hsi.shape
    NC = 20  # PCA后的分类
    patchsize1 = 11
    patchsize2 = 11
    batchsize = 64
    # print(hsi.shape)
    # print(lidar.shape)
    # print(type(hsi))
    # print(type(lidar))

    # 归一化
    for i in range(l):
        minimal = hsi[:, :, i].min()
        maximal = hsi[:, :, i].max()
        hsi[:, :, i] = (hsi[:, :, i] - minimal)/(maximal - minimal)

    minimal = lidar.min()
    maximal = lidar.max()
    Data2 = (lidar - minimal)/(maximal - minimal)

    # PCA降维
    PC = np.reshape(hsi, (m * n, l))
    pca = PCA(n_components=NC, copy=True, whiten=False)
    PC = pca.fit_transform(PC)
    PC = np.reshape(PC, (m, n, NC))

    # 边界插值，下面去边界上的中心像素点需要用到
    temp = PC[:, :, 0]
    pad_width = np.floor(patchsize1 / 2)
    pad_width = np.int_(pad_width)
    temp2 = np.pad(temp, pad_width, 'symmetric')
    [m2, n2] = temp2.shape
    x = np.empty((m2, n2, NC), dtype='float32')

    for i in range(NC):
        temp = PC[:, :, i]
        pad_width = np.floor(patchsize1 / 2)
        pad_width = np.int_(pad_width)
        temp2 = np.pad(temp, pad_width, 'symmetric')
        x[:, :, i] = temp2

    x2 = Data2
    pad_width2 = np.floor(patchsize2 / 2)
    pad_width2 = np.int_(pad_width2)
    temp2 = np.pad(x2, pad_width2, 'symmetric')
    x2 = temp2

    # 构建HSI的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch = np.empty((TrainNum, NC, patchsize1, patchsize1), dtype='float32')
    TrainLabel = np.empty(TrainNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TrainPatch[i, :, :, :] = patch
        patchlabel = TrLabel[ind1[i], ind2[i]]
        TrainLabel[i] = patchlabel

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch = np.empty((TestNum, NC, patchsize1, patchsize1), dtype='float32')
    TestLabel = np.empty(TestNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TestPatch[i, :, :, :] = patch
        patchlabel = TsLabel[ind1[i], ind2[i]]
        TestLabel[i] = patchlabel

    # print('Training size and testing size of HSI are:', TrainPatch.shape, 'and', TestPatch.shape)

    # 构建LiDAR的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch2 = np.empty((TrainNum, 1, patchsize2, patchsize2), dtype='float32')
    TrainLabel2 = np.empty(TrainNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, 1))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (1, patchsize2, patchsize2))
        TrainPatch2[i, :, :, :] = patch
        patchlabel2 = TrLabel[ind1[i], ind2[i]]
        TrainLabel2[i] = patchlabel2

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch2 = np.empty((TestNum, 1, patchsize2, patchsize2), dtype='float32')
    TestLabel2 = np.empty(TestNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, 1))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (1, patchsize2, patchsize2))
        TestPatch2[i, :, :, :] = patch
        patchlabel2 = TsLabel[ind1[i], ind2[i]]
        TestLabel2[i] = patchlabel2
    
    # tr90 = np.empty([819, NC, 11, 11], dtype='float32')
    # tr180 = np.empty([819, NC, 11, 11], dtype='float32')
    # tr270 = np.empty([819, NC, 11, 11], dtype='float32')
    # for i in range(819):
    #     tr90[i, :, :, :] = np.rot90(TrainPatch[i, :, :, :], axes=(1, 2))
    #     tr180[i, :, :, :] = np.rot90(tr90[i, :, :, :], axes=(1, 2))
    #     tr270[i, :, :, :] = np.rot90(tr180[i, :, :, :], axes=(1, 2))
    # TrainPatch = np.concatenate([TrainPatch, tr90, tr180, tr270], axis=0)

    # tr90 = np.empty([819, 1, 11, 11], dtype='float32')
    # tr180 = np.empty([819, 1, 11, 11], dtype='float32')
    # tr270 = np.empty([819, 1, 11, 11], dtype='float32')
    # for i in range(819):
    #     tr90[i, :, :, :] = np.rot90(TrainPatch2[i, :, :, :], axes=(1, 2))
    #     tr180[i, :, :, :] = np.rot90(tr90[i, :, :, :], axes=(1, 2))
    #     tr270[i, :, :, :] = np.rot90(tr180[i, :, :, :], axes=(1, 2))
    # TrainPatch2 = np.concatenate([TrainPatch2, tr90, tr180, tr270], axis=0)
    # TrainLabel = np.concatenate([TrainLabel, TrainLabel, TrainLabel, TrainLabel], axis=0)

    TestPatch1 = torch.from_numpy(TestPatch)
    TestPatch2 = torch.from_numpy(TestPatch2)
    TestLabel1 = torch.from_numpy(TestLabel) - 1
    TestLabel = TestLabel1.long()

    TrainPatch1 = torch.from_numpy(TrainPatch)
    TrainPatch2 = torch.from_numpy(TrainPatch2)
    TrainLabel1 = torch.from_numpy(TrainLabel) - 1
    TrainLabel = TrainLabel1.long()
    dataset = dataf.TensorDataset(TrainPatch1, TrainPatch2, TrainLabel)
    train_loader = dataf.DataLoader(dataset, batch_size=batchsize, shuffle=True)

    return train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel

# train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = get_Trento()
# print(len(train_loader.dataset))
# print(TestLabel.shape)


def get_MUUFL():
    hsi = loadmat('./dataset/MUUFL//hsi.mat')
    lidar = loadmat('./dataset/MUUFL//lidar.mat')
    TrLabel = loadmat('./dataset/MUUFL//train_label.mat')
    TsLabel = loadmat('./dataset/MUUFL//test_label.mat')


    TrLabel = TrLabel['train_label']
    TsLabel = TsLabel['test_label']

    hsi = hsi['hsi']
    hsi = hsi.astype(np.float32)
    lidar = lidar['lidar']
    lidar = lidar.astype(np.float32)
    m, n, l = hsi.shape
    NC = 20  # PCA后的分类
    patchsize1 = 9
    patchsize2 = 9
    batchsize = 64
    # print(hsi.shape)
    # print(lidar.shape)
    # print(type(hsi))
    # print(type(lidar))

    # 归一化
    for i in range(l):
        minimal = hsi[:, :, i].min()
        maximal = hsi[:, :, i].max()
        hsi[:, :, i] = (hsi[:, :, i] - minimal)/(maximal - minimal)
    
    minimal = lidar[:, :, 0].min()
    maximal = lidar[:, :, 0].max()
    lidar[:, :, 0] = (lidar[:, :, 0] - minimal)/(maximal - minimal)
    minimal = lidar[:, :, 1].min()
    maximal = lidar[:, :, 1].max()
    lidar[:, :, 1] = (lidar[:, :, 1] - minimal)/(maximal - minimal)


    # PCA降维
    PC = np.reshape(hsi, (m * n, l))
    pca = PCA(n_components=NC, copy=True, whiten=False)
    PC = pca.fit_transform(PC)
    PC = np.reshape(PC, (m, n, NC))

    # 边界插值，下面去边界上的中心像素点需要用到
    temp = PC[:, :, 0]
    pad_width = np.floor(patchsize1 / 2)
    pad_width = np.int_(pad_width)
    temp2 = np.pad(temp, pad_width, 'symmetric')
    [m2, n2] = temp2.shape
    x = np.empty((m2, n2, NC), dtype='float32')

    for i in range(NC):
        temp = PC[:, :, i]
        pad_width = np.floor(patchsize1 / 2)
        pad_width = np.int_(pad_width)
        temp2 = np.pad(temp, pad_width, 'symmetric')
        x[:, :, i] = temp2

    x2 = np.empty((m2, n2, 2), dtype='float32')
    temp1 = lidar[:, :, 0]
    pad_width2 = np.floor(patchsize2 / 2)
    pad_width2 = np.int_(pad_width2)
    temp1 = np.pad(temp1, pad_width2, 'symmetric')
    x2[:, :, 0] = temp1
    temp2 = lidar[:, :, 1]
    pad_width2 = np.floor(patchsize2 / 2)
    pad_width2 = np.int_(pad_width2)
    temp2 = np.pad(temp2, pad_width2, 'symmetric')
    x2[:, :, 1] = temp2

    # 构建HSI的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch = np.empty((TrainNum, NC, patchsize1, patchsize1), dtype='float32')
    TrainLabel = np.empty(TrainNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TrainPatch[i, :, :, :] = patch
        patchlabel = TrLabel[ind1[i], ind2[i]]
        TrainLabel[i] = patchlabel

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch = np.empty((TestNum, NC, patchsize1, patchsize1), dtype='float32')
    TestLabel = np.empty(TestNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TestPatch[i, :, :, :] = patch
        patchlabel = TsLabel[ind1[i], ind2[i]]
        TestLabel[i] = patchlabel

    # print('Training size and testing size of HSI are:', TrainPatch.shape, 'and', TestPatch.shape)

    # 构建LiDAR的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch2 = np.empty((TrainNum, 2, patchsize2, patchsize2), dtype='float32')
    TrainLabel2 = np.empty(TrainNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, 2))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (2, patchsize2, patchsize2))
        TrainPatch2[i, :, :, :] = patch
        patchlabel2 = TrLabel[ind1[i], ind2[i]]
        TrainLabel2[i] = patchlabel2

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch2 = np.empty((TestNum, 2, patchsize2, patchsize2), dtype='float32')
    TestLabel2 = np.empty(TestNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, 2))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (2, patchsize2, patchsize2))
        TestPatch2[i, :, :, :] = patch
        patchlabel2 = TsLabel[ind1[i], ind2[i]]
        TestLabel2[i] = patchlabel2

    # [ind1, ind2] = np.where(TrLabel != 0)
    # TrainNum = len(ind1)
    # tr90 = np.empty([TrainNum, NC, 11, 11], dtype='float32')
    # tr180 = np.empty([TrainNum, NC, 11, 11], dtype='float32')
    # tr270 = np.empty([TrainNum, NC, 11, 11], dtype='float32')
    # for i in range(len(TrLabel)):
    #     tr90[i, :, :, :] = np.rot90(TrainPatch[i, :, :, :], axes=(1, 2))
    #     tr180[i, :, :, :] = np.rot90(tr90[i, :, :, :], axes=(1, 2))
    #     tr270[i, :, :, :] = np.rot90(tr180[i, :, :, :], axes=(1, 2))
    # TrainPatch = np.concatenate([TrainPatch, tr90, tr180, tr270], axis=0)


    # tr90 = np.empty([TrainNum, 2, 11, 11], dtype='float32')
    # tr180 = np.empty([TrainNum, 2, 11, 11], dtype='float32')
    # tr270 = np.empty([TrainNum, 2, 11, 11], dtype='float32')
    # for i in range(len(TrLabel)):
    #     tr90[i, :, :, :] = np.rot90(TrainPatch2[i, :, :, :], axes=(1, 2))
    #     tr180[i, :, :, :] = np.rot90(tr90[i, :, :, :], axes=(1, 2))
    #     tr270[i, :, :, :] = np.rot90(tr180[i, :, :, :], axes=(1, 2))
    # TrainPatch2 = np.concatenate([TrainPatch2, tr90, tr180, tr270], axis=0)
    # TrainLabel = np.concatenate([TrainLabel, TrainLabel, TrainLabel, TrainLabel], axis=0)

    TestPatch1 = torch.from_numpy(TestPatch)
    TestPatch2 = torch.from_numpy(TestPatch2)
    TestLabel1 = torch.from_numpy(TestLabel) - 1
    TestLabel = TestLabel1.long()

    TrainPatch1 = torch.from_numpy(TrainPatch)
    TrainPatch2 = torch.from_numpy(TrainPatch2)
    TrainLabel1 = torch.from_numpy(TrainLabel) - 1
    TrainLabel = TrainLabel1.long()


    dataset = dataf.TensorDataset(TrainPatch1, TrainPatch2, TrainLabel)
    train_loader = dataf.DataLoader(dataset, batch_size=batchsize, shuffle=True)

    return train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel


def get_Augsburg():
    hsi = loadmat('./dataset/Augsburg//data_HS_LR.mat')
    lidar = loadmat('./dataset/Augsburg//data_SAR_HR.mat')
    TrLabel = loadmat('./dataset/Augsburg//TrainImage.mat')
    TsLabel = loadmat('./dataset/Augsburg//TestImage.mat')


    TrLabel = TrLabel['TrainImage']
    TsLabel = TsLabel['TestImage']

    hsi = hsi['data_HS_LR']
    hsi = hsi.astype(np.float32)
    lidar = lidar['data_SAR_HR']
    lidar = lidar.astype(np.float32)
    m, n, l = hsi.shape
    NC = 20  # PCA后的分类
    patchsize1 = 9
    patchsize2 = 9
    batchsize = 64
    # print(hsi.shape)
    # print(lidar.shape)
    # print(type(hsi))
    # print(type(lidar))

    # 归一化
    for i in range(l):
        minimal = hsi[:, :, i].min()
        maximal = hsi[:, :, i].max()
        hsi[:, :, i] = (hsi[:, :, i] - minimal)/(maximal - minimal)
    _, _, l1 = lidar.shape
    for i in range(l1):
        minimal = lidar[:, :, i].min()
        maximal = lidar[:, :, i].max()
        lidar[:, :, i] = (lidar[:, :, i] - minimal)/(maximal - minimal)


    # PCA降维
    PC = np.reshape(hsi, (m * n, l))
    pca = PCA(n_components=NC, copy=True, whiten=False)
    PC = pca.fit_transform(PC)
    PC = np.reshape(PC, (m, n, NC))

    # 边界插值，下面去边界上的中心像素点需要用到
    temp = PC[:, :, 0]
    pad_width = np.floor(patchsize1 / 2)
    pad_width = int(pad_width)
    temp2 = np.pad(temp, pad_width, 'symmetric')
    [m2, n2] = temp2.shape
    x = np.empty((m2, n2, NC), dtype='float32')

    for i in range(NC):
        temp = PC[:, :, i]
        pad_width = np.floor(patchsize1 / 2)
        pad_width = int(pad_width)
        temp2 = np.pad(temp, pad_width, 'symmetric')
        x[:, :, i] = temp2

    x2 = np.empty((m2, n2, l1), dtype='float32')
    for i in range(l1):
        temp1 = lidar[:, :, i]
        pad_width2 = np.floor(patchsize2 / 2)
        pad_width2 = int(pad_width2)
        temp1 = np.pad(temp1, pad_width2, 'symmetric')
        x2[:, :, i] = temp1


    # 构建HSI的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch = np.empty((TrainNum, NC, patchsize1, patchsize1), dtype='float32')
    TrainLabel = np.empty(TrainNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TrainPatch[i, :, :, :] = patch
        patchlabel = TrLabel[ind1[i], ind2[i]]
        TrainLabel[i] = patchlabel

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch = np.empty((TestNum, NC, patchsize1, patchsize1), dtype='float32')
    TestLabel = np.empty(TestNum)
    ind3 = ind1 + pad_width
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = x[(ind3[i] - pad_width):(ind3[i] + pad_width + 1), (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize1 * patchsize1, NC))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (NC, patchsize1, patchsize1))
        TestPatch[i, :, :, :] = patch
        patchlabel = TsLabel[ind1[i], ind2[i]]
        TestLabel[i] = patchlabel

    # print('Training size and testing size of HSI are:', TrainPatch.shape, 'and', TestPatch.shape)

    # 构建LiDAR的训练集和测试集
    [ind1, ind2] = np.where(TrLabel != 0)
    TrainNum = len(ind1)
    TrainPatch2 = np.empty((TrainNum, l1, patchsize2, patchsize2), dtype='float32')
    TrainLabel2 = np.empty(TrainNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, l1))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (l1, patchsize2, patchsize2))
        TrainPatch2[i, :, :, :] = patch
        patchlabel2 = TrLabel[ind1[i], ind2[i]]
        TrainLabel2[i] = patchlabel2

    [ind1, ind2] = np.where(TsLabel != 0)
    TestNum = len(ind1)
    TestPatch2 = np.empty((TestNum, l1, patchsize2, patchsize2), dtype='float32')
    TestLabel2 = np.empty(TestNum)
    ind3 = ind1 + pad_width2
    ind4 = ind2 + pad_width2
    for i in range(len(ind1)):
        patch = x2[(ind3[i] - pad_width2):(ind3[i] + pad_width2 + 1), (ind4[i] - pad_width2):(ind4[i] + pad_width2 + 1)]
        patch = np.reshape(patch, (patchsize2 * patchsize2, l1))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (l1, patchsize2, patchsize2))
        TestPatch2[i, :, :, :] = patch
        patchlabel2 = TsLabel[ind1[i], ind2[i]]
        TestLabel2[i] = patchlabel2

    TestPatch1 = torch.from_numpy(TestPatch)
    TestPatch2 = torch.from_numpy(TestPatch2)
    TestLabel1 = torch.from_numpy(TestLabel) - 1
    TestLabel = TestLabel1.long()

    TrainPatch1 = torch.from_numpy(TrainPatch)
    TrainPatch2 = torch.from_numpy(TrainPatch2)
    TrainLabel1 = torch.from_numpy(TrainLabel) - 1
    TrainLabel = TrainLabel1.long()


    dataset = dataf.TensorDataset(TrainPatch1, TrainPatch2, TrainLabel)
    train_loader = dataf.DataLoader(dataset, batch_size=batchsize, shuffle=True)

    return train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel

# train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = get_MUUFL()

# print(len(train_loader.dataset))
# print(TrainLabel.shape)
# print(TestLabel.shape)

