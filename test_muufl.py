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
import genotypes
import torch.utils.data as dataf
from utils import init_pop, decodeMUUFL, genotype
from thop import profile


# seed = 0
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# random.seed(seed)
# np.random.seed(seed)
# os.environ['PYTHONHASHSEED'] = str(seed)

TsLabel = loadmat('./dataset/MUUFL/test_label.mat')['test_label']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
patchsize = 7

batchsize = 64
EPOCH = 200
LR = 0.0005
# NC = 20
pop_num = 20

popList = init_pop(pop_num)
genotype1 = genotype(popList[0])
# arch = [0.37030025359833885, 6.032127530033539, 1.7564292371655488, 0.3346421918084955,
#         0.06467068462523151, 1.2312140332555708, 0.4248686063166426, 4.412592181192134,
#         2.506108445344933, 1.2684525637558002, 3.4676888601293907, 3.6593188470455433,
#         0.9935812294009383, 0.16881843688410747, 3.8622274710427624, 6.572696715280934,
#         0.13431266007391973, 4.564033480556686, 4.369458264475233, 1.1698920948798213,
#         3.8260435150902423, 3.03875019927811, 3.815953470086426, 4.759146392968255]
# arch = [0.23617112819295238, 1.2302373353025717, 1.0538958646265295, 1.1554855152672858, 1.3984456532602787, 0.15254291515560747, 1.6350169141818176, 0.4576816117969503, 2.1453339344999733, 0.044225123662054444, 2.061087069937353, 2.4633583809640314, 1.3440860567964819, 4.687904091829026, 3.338714502631145, 2.2905871607595034, 0.17122810641597308, 4.031829515883788, 1.6231359885133505, 1.4548325398762716] #10
# arch = [1.3895215540781902, 1.8097832423258928, 1.83712985841709, 4.5721179219530015, 0.5372177788698052, 3.9007323293959364, 0.9173063381337927, 6.0993647877234425, 3.1434312467392824, 0.012852153043128811, 3.0845502599834527, 4.1075809024424625, 3.176002291447416, 0.46831468152505984, 3.8507145370770073, 0.54478551647045] #20
arch = [0.3646542055512503, 3.816283513081193, 1.118653141368613, 5.213516475207657, 0.39868547942017385, 2.8040655667364494, 0.825070951899183, 4.5985495909216585, 2.9952451934488993, 3.811880483006633, 2.72936724723431, 3.9478108867284214] #30
# arch = [1.8701212167393946, 5.341836584416298, 0.05677527879357869, 3.7315112206163654, 2.1318968615017337, 5.251440764584448, 1.8102117097431067, 0.4598801294693763, 2.556449426317773, 2.0642085940813177, 0.5906109327049518, 4.743920266111262, 1.0719999137958502, 0.09293344269695059, 3.7585464848068884, 6.091973957185973, 4.557761795267907, 3.7430930235425715, 5.6976295849010565, 2.6103985871885635] #40
cnn = decodeMUUFL(C=32, CLASSES=11, arch=arch, epoch=0, drop_path_prob=0.3).to(device)
print(cnn)
total_params = sum(p.numel() for p in cnn.parameters())/1e6
print("total_params: ", total_params)
input1 = torch.randn(1, 20, patchsize, patchsize).to(device)
input2 = torch.randn(1, 2, patchsize, patchsize).to(device)
flops, _ = profile(cnn, inputs=(input1, input2))
flops = flops / 1e6  # 将FLOPs转换为M FLOPs
print("flops: ", flops)
# summary(cnn, input_size=[(1, 20, patchsize, patchsize), (1, 2, patchsize, patchsize)])
# summary(cnn, input_size=[(1, 20, 11, 11),(1, 1, 11, 11)])
# input = torch.randn(1, 20, 11, 11).cuda()
# input2 = torch.randn(1, 1, 11, 11).cuda()
# macs, params = profile(cnn, inputs=(input, input2, ))
# print("macs: ", macs, "params: ", params)

train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = datasets_patch.get_MUUFL(patchsize)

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
        torch.save(cnn.state_dict(), './weight/muufl/net_params_FusionWeight_' + str(patchsize) + '.pkl')
        BestAcc = accuracy
    cnn.train()

torch.cuda.synchronize()
end = time.time()
# print(end - start)
Train_time = end - start

# # test each class accuracy
# # divide test set into many subsets

# load the saved parameters
cnn.load_state_dict(torch.load('./weight/muufl/net_params_FusionWeight_' + str(patchsize) + '.pkl'))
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
    AA += EachAcc[i] / 11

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

scipy.io.savemat('./maps/MUUFL_' + str(patchsize) + '.mat', mdict={'my_data': xxx})
