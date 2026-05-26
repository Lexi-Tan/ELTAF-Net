import os
import random
import time
import numpy as np
import torch
from torch import nn
import datasets_patch
import scipy
from scipy.io import loadmat
import genotypes
import torch.utils.data as dataf
from utils import init_pop, decodeAugsburg, genotype
from thop import profile
# from thop import profile


# seed = 0
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# random.seed(seed)
# np.random.seed(seed)
# os.environ['PYTHONHASHSEED'] = str(seed)

TsLabel = loadmat('./dataset/Augsburg/TestImage.mat')['TestImage']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
patchsize = 7
batchsize = 64
EPOCH = 200
LR = 0.0005
# NC = 20
pop_num = 20

# popList = init_pop(pop_num)
# genotype1 = genotype(popList[0])
# arch = [1.4180142973524377, 0.15668868475490394, 0.29291297023930696, 4.990571698672567,
#         1.117364108962497, 3.064211862328564, 0.7534973015659021, 5.666051377266798, 
#         3.399095468898769, 5.203108470504633, 3.574804334497216, 3.6854742586788, 
#         1.584566530585917, 4.823654714103444, 3.486676992119946, 4.589931106046073]
# arch = [1.827683789999739, 1.9069515202810283, 0.80862099538708, 5.822233507679803, 2.840788860894072, 0.8031390456785836, 2.9473018266536677, 1.8825951019081237] #10
# arch = [1.7698168167406494, 2.8337010289081777, 0.8746378767574114, 2.113958217653189, 2.0986242026072706, 0.2792193935023648, 1.4715985786855548, 0.8713566297929315] #20
# arch = [1.3574214037502037, 4.002183819965943, 1.862584557804585, 0.2293398583527505,
#         0.43853485133128756, 1.658170660732341, 0.5340288347574299, 4.504031709660252] #30
arch = [1.0881665220711354, 1.9281433082477957, 0.7337687309775496, 4.200677994962443, 0.08571202360274832, 0.7189011889385134, 0.5889811110372412, 6.374443997854504, 2.1117315971314596, 0.656641185684974, 3.552991056577196, 2.2311068395291915] #40
cnn = decodeAugsburg(C=32, CLASSES=11, arch=arch, epoch=0, drop_path_prob=0.3).to(device)
print(cnn)
total_params = sum(p.numel() for p in cnn.parameters())/1e6
print("total_params: ", total_params)
input1 = torch.randn(1, 20, patchsize, patchsize).to(device)
input2 = torch.randn(1, 4, patchsize, patchsize).to(device)
flops, _ = profile(cnn, inputs=(input1, input2))
flops = flops / 1e6  # 将FLOPs转换为M FLOPs
print("flops: ", flops)

# summary(cnn, input_size=[(1, 20, 11, 11),(1, 1, 11, 11)])
# input = torch.randn(1, 20, 11, 11).cuda()
# input2 = torch.randn(1, 1, 11, 11).cuda()
# macs, params = profile(cnn, inputs=(input, input2, ))
# print("macs: ", macs, "params: ", params)


train_loader, TrainPatch1, TrainPatch2, TrainLabel, TestPatch1, TestPatch2, TestLabel = datasets_patch.get_Augsburg(patchsize)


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
        torch.save(cnn.state_dict(), './weight/Augsburg/net_params_FusionWeight_' + str(patchsize) + '.pkl')
        BestAcc = accuracy
    cnn.train()

torch.cuda.synchronize()
end = time.time()
# print(end - start)
Train_time = end - start

# # test each class accuracy
# # divide test set into many subsets

# load the saved parameters
cnn.load_state_dict(torch.load('./weight/Augsburg/net_params_FusionWeight_' + str(patchsize) + '.pkl'))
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
    AA += EachAcc[i] / 7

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
end = time.time()
# print(end - start)
Test_time = end - start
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

scipy.io.savemat("./maps/Augsburg_" + str(patchsize) + ".mat", mdict={'my_data': xxx})
