import os
import random
import time
import numpy as np
import torch
from torch import nn
from torchinfo import summary
import datasets_patch
import scipy
from scipy.io import loadmat
from Model.model import NetworkHouston
import genotypes
import torch.utils.data as dataf
from utils import init_pop, decodeHouston, genotype, decodeHoustonLayer
from thop import profile


# seed = 0
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# random.seed(seed)
# np.random.seed(seed)
# os.environ['PYTHONHASHSEED'] = str(seed)

TsLabel = loadmat('./dataset/Houston2013/TSLabel.mat')['TSLabel']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
patchsize = 7
batchsize = 64
EPOCH = 200
LR = 0.0001
# NC = 20
pop_num = 20

popList = init_pop(pop_num)
genotype1 = genotype(popList[0])
# cnn = NetworkHouston(32, len(popList[0]) // 4, 15, genotype1).to(device)
# arch = [0.14538899721885712, 0.7354990869902339, 1.574659325276233, 4.565062505588011, 
#         0.2894990543576923, 4.505980095558791, 1.2860750228180025, 5.994093700870926]
# arch = [1.316308726463746, 6.196499530396491, 0.8606127995914417, 6.925419321707037, 
#         2.0387193840116735, 3.7538111468271467, 1.3886753588478946, 3.67970828472479, 
#         0.774501406321014, 0.6929781802879096, 0.4987786897462434, 0.034081120122345654] #10
# arch = [1.4613554147159469, 3.2265672189623293, 0.8270263431887126, 5.4656782115705465, 
#         0.08246048848393028, 0.21625250898517634, 1.5769611992160064, 5.208794734213272] # 20
arch = [0.09545300923028788, 0.5423225497063708, 0.12782374990085277, 0.8112111480633104, 
        2.296054841870212, 2.819696021685973, 1.1801854740474442, 1.4483458104956557, 
        3.0980024571223765, 3.4740628257754946, 1.3943841141314617, 3.915770562427846, 
        2.413877617536811, 4.43011896469164, 4.8090936637211765, 5.501410685783204, 
        4.440716282364109, 4.296832946732872, 2.1307715382359476, 4.3767050395044285, 
        1.5605474176352114, 3.479016771140097, 4.95180494092034, 4.398256154032892] # 30
# arch = [1.3057556883256893, 4.065570453915095, 0.31833567684639563, 0.8873200517461022,
#         1.5978767075456453, 0.453437717035976, 0.08975454946273698, 3.654517904158813] #40


cnn = decodeHouston(C=32, CLASSES=15, arch=arch, epoch=0, drop_path_prob=0.3).to(device)
# cnn = decodeHoustonLayer(C=32, CLASSES=15, arch=arch, epoch=0, layer=3, drop_path_prob=0.3).to(device)
print(cnn)
total_params = sum(p.numel() for p in cnn.parameters())/1e6
print("total_params: ", total_params)
input1 = torch.randn(1, 20, patchsize, patchsize).to(device)
input2 = torch.randn(1, 1, patchsize, patchsize).to(device)
flops, _ = profile(cnn, inputs=(input1, input2))
flops = flops / 1e6  # 将FLOPs转换为M FLOPs
print("flops: ", flops)
# summary(cnn, input_size=[(1, 20, patchsize, patchsize), (1, 1, patchsize, patchsize)])
# summary(cnn, input_size=[(1, 20, 11, 11),(1, 1, 11, 11)])
# input = torch.randn(1, 20, 11, 11).cuda()
# input2 = torch.randn(1, 1, 11, 11).cuda()
# macs, params = profile(cnn, inputs=(input, input2, ))
# print("macs: ", macs, "params: ", params)


train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = datasets_patch.get_dataset(patchsize)


optimizer = torch.optim.Adam(cnn.parameters(), lr=LR, weight_decay=0.0001)
loss_func = nn.CrossEntropyLoss()

BestAcc = 0

torch.cuda.synchronize()
start = time.time()

# train and test the designed model
for epoch in range(EPOCH):
    loss_list = []
    for step, (b_x1, b_x2, b_y) in enumerate(train_loader):
        # move train data to GPU
        b_x1 = b_x1.to(device)
        b_x2 = b_x2.to(device)
        b_y = b_y.to(device)
        out = cnn(b_x1, b_x2)
        loss = loss_func(out, b_y)

        optimizer.zero_grad()  # clear gradients for this training step
        loss.backward()  # backpropagation, compute gradients
        optimizer.step()  # apply gradients
        # print(loss.data.cpu().numpy())

        loss_list.append(loss.data.cpu().numpy())
    # print('Epoch: ', epoch + 1, '| train loss: %.4f' % (sum(loss_list) / len(loss_list)))

    cnn.eval()
    pred_y = np.empty((len(TestLabel)), dtype='float32')
    number = len(TestLabel) // 5000
    for i in range(number):
        temp = TestPatch1[i * 5000:(i + 1) * 5000, :, :]
        temp = temp.to(device)
        temp1 = TestPatch2[i * 5000:(i + 1) * 5000, :, :]
        temp1 = temp1.to(device)
        temp2 = cnn(temp, temp1)
        # temp2 = w2 * cnn(temp, temp1)[2] + w1 * cnn(temp, temp1)[1] + w0 * cnn(temp, temp1)[0]
        temp3 = torch.max(temp2, 1)[1].squeeze()
        pred_y[i * 5000:(i + 1) * 5000] = temp3.data.cpu().numpy()
        del temp, temp2, temp3

    if (i + 1) * 5000 < len(TestLabel):
        temp = TestPatch1[(i + 1) * 5000:len(TestLabel), :, :]
        temp = temp.to(device)
        temp1 = TestPatch2[(i + 1) * 5000:len(TestLabel), :, :]
        temp1 = temp1.to(device)
        temp2 = cnn(temp, temp1)
        # temp2 = w2 * cnn(temp, temp1)[2] + w1 * cnn(temp, temp1)[1] + w0 * cnn(temp, temp1)[0]
        temp3 = torch.max(temp2, 1)[1].squeeze()
        pred_y[(i + 1) * 5000:len(TestLabel)] = temp3.data.cpu().numpy()
        del temp, temp2, temp3
    pred_y = torch.from_numpy(pred_y).long()
    accuracy = torch.sum(pred_y == TestLabel).type(torch.FloatTensor) / TestLabel.size(0)
    print('Epoch: ', epoch + 1, '| train loss: %.6f' % (sum(loss_list) / len(loss_list)),
        '| Validation accuracy: %.6f' % accuracy)
    if accuracy > BestAcc:
        torch.save(cnn.state_dict(), './weight/houston/net_params_FusionWeight_' + str(patchsize) + '.pkl')
        BestAcc = accuracy
    cnn.train()

torch.cuda.synchronize()
end = time.time()
# print(end - start)
Train_time = end - start

# # test each class accuracy
# # divide test set into many subsets

# load the saved parameters
cnn.load_state_dict(torch.load('./weight/houston/net_params_FusionWeight_' + str(patchsize) + '.pkl'))
cnn.eval()

torch.cuda.synchronize()
start = time.time()

pred_y = np.empty((len(TestLabel)), dtype='float32')
number = len(TestLabel) // 5000

cnn.eval()
pred_y = np.empty((len(TestLabel)), dtype='float32')
number = len(TestLabel) // 5000
for i in range(number):
    temp = TestPatch1[i * 5000:(i + 1) * 5000, :, :]
    temp = temp.to(device)
    temp1 = TestPatch2[i * 5000:(i + 1) * 5000, :, :]
    temp1 = temp1.to(device)
    temp2 = cnn(temp, temp1)
    # temp2 = w2 * cnn(temp, temp1)[2] + w1 * cnn(temp, temp1)[1] + w0 * cnn(temp, temp1)[0]
    temp3 = torch.max(temp2, 1)[1].squeeze()
    pred_y[i * 5000:(i + 1) * 5000] = temp3.data.cpu().numpy()
    del temp, temp2, temp3

if (i + 1) * 5000 < len(TestLabel):
    temp = TestPatch1[(i + 1) * 5000:len(TestLabel), :, :]
    temp = temp.to(device)
    temp1 = TestPatch2[(i + 1) * 5000:len(TestLabel), :, :]
    temp1 = temp1.to(device)
    temp2 = cnn(temp, temp1)
    # temp2 = w2 * cnn(temp, temp1)[2] + w1 * cnn(temp, temp1)[1] + w0 * cnn(temp, temp1)[0]
    temp3 = torch.max(temp2, 1)[1].squeeze()
    pred_y[(i + 1) * 5000:len(TestLabel)] = temp3.data.cpu().numpy()
    del temp, temp2, temp3

end = time.time()
# print(end - start)
Test_time = end - start

pred_y = torch.from_numpy(pred_y).long()
OA = torch.sum(pred_y == TestLabel).type(torch.FloatTensor) / TestLabel.size(0)
Classes = np.unique(TestLabel)
EachAcc = np.empty(len(Classes))

for i in range(len(Classes)):
    cla = Classes[i]
    right = 0
    sum = 0

    for j in range(len(TestLabel)):
        if TestLabel[j] == cla:
            sum += 1
        if TestLabel[j] == cla and pred_y[j] == cla:
            right += 1

    EachAcc[i] = right.__float__() / sum.__float__()

AA = 0
# print(EachAcc, Classes)
for i in range(len(Classes)):
    AA += EachAcc[i] / 15

# print('OA: ',OA)
# print(EachAcc)
# print('AA: ', AA)

leibiaonum = 0
cla_num = [0 for _ in range(len(Classes))]
for i in range(len(TestLabel)):
    if TestLabel[i] != 0:
        cla_num[TestLabel[i] - 1] += 1
        leibiaonum += 1

fenlei = [0 for _ in range(len(Classes))]
for i in range(len(Classes)):
    for j in range(len(TestLabel)):
        if pred_y[j] == i:
            fenlei[i] += 1


kapa_x = 0
for i in range(len(Classes)):
    kapa_x += fenlei[i] * cla_num[i]

kapal_x = kapa_x / (leibiaonum * leibiaonum)
kappa_x = (OA - kapal_x) / (1 - kapal_x)
# print("kappa: ", kappa_x)


torch.cuda.synchronize()

Final_OA = OA

print('The Acc is: ', EachAcc)
print('The OA is: ', Final_OA.item())
print('The AA is: ', AA)
print('The Kappa is: ', kappa_x.item())
print('The Training time is: ', Train_time)
print('The Test time is: ', Test_time)

# Houston2013
(row, col) = TsLabel.shape
list_result = np.zeros((row, col))

cnt = 0
for i in range(row):
    for j in range(col):
        if TsLabel[i][j] != 0:
            list_result[i][j] = pred_y[cnt] + 1
            cnt += 1

xxx = list_result.astype(np.uint8)

scipy.io.savemat('./maps/Houston_' + str(patchsize) + '.mat', mdict={'my_data': xxx})
