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
from Model.model import NetworkTrento
import genotypes
import torch.utils.data as dataf
from utils import init_pop, decodeTrento, genotype
from thop import profile


# seed = 0
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# random.seed(seed)
# np.random.seed(seed)
# os.environ['PYTHONHASHSEED'] = str(seed)

TsLabel = loadmat('./dataset/Trento/TSLabel.mat')['TSLabel']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
patchsize = 7

batchsize = 64
EPOCH = 200
LR = 0.0001
# NC = 20
pop_num = 20

popList = init_pop(pop_num)
genotype1 = genotype(popList[0])
# arch = [1.764287823558595, 4.605980727591744, 0.6003932387392579, 4.724105055179536, 
#         0.6477919459683017, 5.108882248192337, 1.3731631335823309, 6.072006669640152, 
#         0.0021260079969964707, 5.2841127876148235, 0.5673639869620519, 1.4450063827534443, 
#         3.304151021452206, 4.5800987381057405, 1.7970261474924876, 4.816184699399081, 
#         0.4425628031768689, 2.2924983567764428, 3.4941003503741546, 6.954137016890104, 
#         2.67167081058924, 6.630348641664047, 4.354985961833832, 0.43033326736990274]
# arch = [1.7262282853573752, 3.848930015742651, 0.41433033888492843, 6.761379476147453, 1.3750030860434723, 1.5604521749810774, 2.0308364534402354, 2.7827282677322613] #10
# arch = [1.7029612936673801, 1.8263346313801736, 1.5946015509888702, 4.260380730731324, 0.6776806621250623, 4.358617072741798, 0.5709438566296117, 3.5482478879293566] #20
arch = [1.0037246089376664, 5.862229506329126, 0.18876823149142563, 5.050584559088978,
        2.4851718405837966, 0.34614669436348733, 0.5220769224057559, 0.2440423477317124,
        3.2782295030578115, 0.7353580418564063, 2.3570360527949847, 6.22604898036324] #30
# arch = [0.5505241564085588, 5.367349022702234, 1.72298678252258, 2.2341219519581186, 1.5768067244950457, 5.935746828910117, 0.11145994623493971, 0.7581725262681344] #40
cnn = decodeTrento(C=32, CLASSES=6, arch=arch, epoch=0, drop_path_prob=0.3).to(device)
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


train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = datasets_patch.get_Trento(patchsize)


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
        torch.save(cnn.state_dict(), './weight/trento/net_params_FusionWeight_' + str(patchsize) + '.pkl')
        BestAcc = accuracy
    cnn.train()

torch.cuda.synchronize()
end = time.time()
# print(end - start)
Train_time = end - start

# # test each class accuracy
# # divide test set into many subsets

# load the saved parameters
cnn.load_state_dict(torch.load('./weight/trento/net_params_FusionWeight_' + str(patchsize) + '.pkl'))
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
    AA += EachAcc[i] / 6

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

scipy.io.savemat("./maps/Trento_' + str(patchsize) + '.mat", mdict={'my_data': xxx})
