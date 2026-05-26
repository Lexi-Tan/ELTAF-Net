# -*- coding: utf-8 -*-
import datetime
import torch
import os
import torch.nn as nn
import numpy as np
import scipy.io as sio
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import wandb
import Model.model as Model
import random
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datasets import get_Augsburg
from genotypes import PRIMITIVES
from utils import init_pop, decodeAugsburg

# seed = 0
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# random.seed(seed)
# np.random.seed(seed)
# os.environ['PYTHONHASHSEED'] = str(seed)

# os.environ["WANDB_API_KEY"] = "55b4730e6a4cc3a4ccacaafaec21320e0ff2153b"
# os.environ["WANDB_MODE"] = "offline"


# wandb.init(
#     # set the wandb project where this run will be logged
#     project="NAS Augsburg third",
    
#     # track hyperparameters and run metadata
#     config={
#     "learning_rate": "0.0001",
#     "loss": "CrossEntropyLoss",
#     "architecture": "CNN",
#     "dataset": "Augsburg"
#     }
# )

class Evocnn:
    def __init__(self,
                 popList=None,
                 train_loader=None,
                 TestPatch1=None,
                 TestPatch2=None,
                 TestLabel=None,
                 trainEpochs=100): # 100
        self.popList = popList
        self.train_loader = train_loader
        self.TestPatch1 = TestPatch1
        self.TestPatch2 = TestPatch2
        self.TestLabel = TestLabel
        self.trainEpochs = trainEpochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def Evocnn_Fitness(self):

        Epoch = self.trainEpochs
        popList = self.popList
        
    
        device = self.device
        train_loader = self.train_loader
        TestLabel = self.TestLabel

        model = decodeAugsburg(C=32, CLASSES=11, arch=popList, epoch=0, drop_path_prob=0.3).to(device)

        # 计算模型参数量
        total_params = sum(p.numel() for p in model.parameters())/1e6

        model.train()

        
        
        criterion = nn.CrossEntropyLoss().to(device)
        # optimer = optim.SGD(model.parameters(), lr=0.01,momentum=0.9)
        optimer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0001)

        for epoch in range(0, Epoch):
            # trained_data = 0
            # loss_list_x = []
            for indx, (image1, image2, label) in enumerate(train_loader):
                image1 = image1.to(device)
                image2 = image2.to(device)
                label = label.to(device)

                out = model(image1, image2)
                loss = criterion(out, label)
  
                loss_m = loss
                loss_x = loss_m.tolist()
                # loss_list_x.append(loss_x)

                optimer.zero_grad()
                loss.backward()
                optimer.step()
                
                # 添加内存释放步骤
                del out, loss, loss_m, image1, image2, label
            
            # 每个epoch结束后清理缓存
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            # del loss_list_x


        model.eval()
        pred_y = np.empty((len(self.TestLabel)), dtype='float32')
        batch_size = 1024  # 减小批次大小
        with torch.no_grad():
            for i in range(0, len(self.TestLabel), batch_size):
                end_idx = min(i + batch_size, len(self.TestLabel))
                temp = self.TestPatch1[i:end_idx].to(self.device)
                temp1 = self.TestPatch2[i:end_idx].to(self.device)
                temp2 = model(temp, temp1)
                temp3 = torch.max(temp2, 1)[1].squeeze()
                pred_y[i:end_idx] = temp3.data.cpu().numpy()
                # 显式清理临时变量
                del temp, temp1, temp2, temp3

        pred_y = torch.from_numpy(pred_y).long()
        accuracy = torch.sum(pred_y == TestLabel).type(torch.FloatTensor) / TestLabel.size(0)
        loss = 1-accuracy.item()
        print('loss: ', loss)
        print("The parameter number of model: ", total_params)
        return [loss,total_params]


class Pop_evo:
    def __init__(self,
                train_loader=None,
                TestPatch1=None,
                TestPatch2=None,
                TestLabel=None,
                pop_num=8,
                pc=0.9,  # 交叉概率
                pm=0.2,  # 变异概率
                popSize=10,  #30
                layer_num=6,
                fusion_num=4):
        self.pop_num = pop_num
        self.train_loader = train_loader
        self.TestPatch1 = TestPatch1
        self.TestPatch2 = TestPatch2
        self.TestLabel = TestLabel
        
        self.pc = pc
        self.pm = pm
        self.layer_num = layer_num
        self.fusion_num = fusion_num
        self.popSize = popSize
        self.trainError1 = None  # 训练误差
        self.trainError2 = None
        self.offspringList = None
        self.popList = None

    def pop_init(self):
        print("population Initialization")
        # pop_num=self.pop_num
        
        popList = init_pop(self.popSize)

        # print(popList)
        self.popList = popList
        self.myFitness(popList)  # 训练误差，当前种群对应的网络训练误差，myFitness可以批量计算多个个体的适应度
        # self.trainErrors=t_errors
        # self.popList=popList

        return self.trainError1, self.trainError2, popList

    def myFitness(self, pop):
        """计算并返回每一个个体经过相同条件的训练之后的在训练集的拟合误差和在测试集的拟合误差"""
        print("__________________")
        print('poplist', pop)
        t_errors = []
        params = []
        print("Compute the fitness of each pop")
        for i in tqdm(range(len(pop))):
            my_cnn = Evocnn(popList=pop[i], train_loader=self.train_loader, 
                           TestPatch1=self.TestPatch1, TestPatch2=self.TestPatch2, 
                           TestLabel=self.TestLabel)
            fitness_cnn = my_cnn.Evocnn_Fitness()
            t_errors.append(fitness_cnn[0])
            params.append(fitness_cnn[1])
            
            # 清理当前模型占用的内存
            del my_cnn
            torch.cuda.empty_cache()  # 清理CUDA缓存
        print("afterevocnn")
        print('poplist_error',t_errors)
        print('poplist_params',params)

        self.trainError1 = t_errors
        self.trainError2 = params
        return t_errors, params


    def binaryTournamentSelect(self, pop, t_errors):
        """二元锦标赛选择更优个体"""
        idx = random.sample(list(range(len(pop))), 2)
        individuals = []
        te = []
        for i in idx:
            individuals.append(pop[i])
            te.append(t_errors[i])

        lss0, s0, cnt = self.my_minloss(te[0], te[1], individuals[0], individuals[1])
        return s0, lss0, idx[cnt]

    def my_minloss(self, lss_a, lss_b, idi_a, idi_b):
        if lss_a >= lss_b:
            lss_c = lss_a
            idi = idi_a
            cnt = 0
        else:
            lss_c = lss_b
            idi = idi_b
            cnt = 1
        return lss_c, idi, cnt

    def my_min(self, a, b):
        c = 0
        if a <= b:
            c = a
        else:
            c = b
        return c

    def mutate(self, g1):
        """
        变异操作
        1: add / delet nodes
        2: change node
        3: change operation
        """

        r = random.random()
        if r <= self.pm:
            l = np.random.rand(3)  # 随机生成变异概率
            for i in range(len(l)):
                if i == 0 and l[i] > 0.5:
                    node = len(g1) // 4
                    minNum = -1 * (node - 2)
                    maxNum = 6 - node + 1
                    A = range(minNum, maxNum)
                    idx = random.sample(A, 1)
                    if idx[0] < 0:
                        g1 = g1[0 : len(g1) + 4 * idx[0]]
                    elif idx[0] > 0:
                        # temp = list(g1[:])
                        for j in range(idx[0]):
                            random1 = np.random.rand(1)
                            g1.append((len(g1) // 4 + 1) * random1[0])
                            random2 = np.random.rand(1)
                            g1.append(len(PRIMITIVES) * random2[0])
                            random3 = np.random.rand(1)
                            g1.append((len(g1) // 4 + 1) * random3[0])
                            random4 = np.random.rand(1)
                            g1.append(len(PRIMITIVES) * random4[0])
                if i == 1 and l[i] > 0.5:
                    n = len(g1) // 2
                    node = 2
                    upper = np.zeros(n)
                    for j in range(n // 2):
                        upper[2 * j] = node
                        upper[2 * j + 1] = node
                        node += 1
                    nodes = np.multiply(upper, np.random.rand(n))
                    prob = np.random.rand(len(g1) // 2)
                    for j in range(n):
                        if prob[j] > 0.5:
                            g1[2 * j] = nodes[j]
                if i == 2 and l[i] > 0.5:
                    n = len(g1) // 2
                    upper = np.zeros(n)
                    for j in range(n // 2):
                        upper[2 * j] = len(PRIMITIVES)
                        upper[2 * j + 1] = len(PRIMITIVES)
                    nodes = np.multiply(upper, np.random.rand(n))
                    prob = np.random.rand(len(g1) // 2)
                    for j in range(n):
                        if prob[j] > 0.5:
                            g1[2 * j + 1] = nodes[j]
  
        g2 = g1
        
        return g2

    def crossover(self, parent1, parent2):
        o1, o2 = parent1, parent2
        r = random.random()
        if r <= self.pc:
            minLen = min(len(parent1), len(parent2))
            prob = np.random.rand(minLen)
            for i in range(len(prob)):
                if prob[i] > 0.5:
                    temp = o1[i]
                    o1[i] = o2[i]
                    o2[i] = temp  
  

        return o1, o2

    def offspringGenerate(self):
        """生成并返回子代个体"""
        popList = self.popList
        popList1 = popList[:]
    
        matingPool = []
        offspringList = []
        
        # 修复这里的错误引用，应该使用self.trainError1而不是self.trainError
        while len(matingPool) < self.pop_num:
            parent, parent_loss, idx = self.binaryTournamentSelect(popList1, self.trainError1)
            del popList1[idx]
            matingPool.append(list(parent))
            
        while (len(matingPool) != 0):
            poolSize = len(matingPool)
            idx = random.sample(list(range(poolSize)), 2)
            p1 = matingPool[idx[0]]
            p2 = matingPool[idx[1]]
            # Crossover
            offspring1, offspring2 = self.crossover(p1, p2)
            # mutation
            offspring1 = self.mutate(offspring1)
            offspring2 = self.mutate(offspring2)
            offspringList.append(offspring1)
            offspringList.append(offspring2)
            if idx[0] > idx[1]:
                matingPool.pop(idx[0])  # 弹出对应的个体
                matingPool.pop(idx[1])
            else:
                matingPool.pop(idx[1])
                matingPool.pop(idx[0])
        self.offspringList = offspringList
        print("---offspringlist----cross--- mute---")
        print("offspring List: ", offspringList)
        print("offspring list len:", len(offspringList))
        return offspringList

    def envSelect(self):
        print("environment select")

        popList1 = self.popList
        trainErrors1 = self.trainError1
        trainErrors2 = self.trainError2

        offspringList = self.offspringList
        offspring_trainErrors, offspring_trainParams = self.myFitness(offspringList)

        """在父代和子代组成的大种群中筛选出规定数量的优秀个体"""
        newPopList = []
        newTrainErrors = []

        popList = popList1 + offspringList
        # popList = np.concatenate((popList1, offspringList), axis=0)
        
        # 合并父代和子代的目标函数值
        trainErrors1 = trainErrors1 + offspring_trainErrors
        trainErrors2 = trainErrors2 + offspring_trainParams

        # 将种群个体和对应的两个目标函数值组合
        combined_pop = list(zip(popList, trainErrors1, trainErrors2))

        # 使用非支配排序筛选出非支配解
        def non_dominated_sort(pop_with_fitness):
            non_dominated_fronts = []
            S = [[] for _ in range(len(pop_with_fitness))]
            n = [0] * len(pop_with_fitness)
            rank = [0] * len(pop_with_fitness)

            for p_idx, p in enumerate(pop_with_fitness):
                for q_idx, q in enumerate(pop_with_fitness):
                    if p_idx == q_idx:
                        continue
                    # 判断 p 是否支配 q
                    p_dominates_q = p[1] <= q[1] and p[2] <= q[2] and (p[1] < q[1] or p[2] < q[2])
                    # 判断 q 是否支配 p
                    q_dominates_p = q[1] <= p[1] and q[2] <= p[2] and (q[1] < p[1] or q[2] < p[2])

                    if p_dominates_q:
                        S[p_idx].append(q_idx)
                    elif q_dominates_p:
                        n[p_idx] += 1

                if n[p_idx] == 0:
                    rank[p_idx] = 0
                    if not non_dominated_fronts:
                        non_dominated_fronts.append([])
                    non_dominated_fronts[0].append(p_idx)

            i = 0
            while i < len(non_dominated_fronts):
                Q = []
                for p_idx in non_dominated_fronts[i]:
                    for q_idx in S[p_idx]:
                        n[q_idx] -= 1
                        if n[q_idx] == 0:
                            rank[q_idx] = i + 1
                            Q.append(q_idx)
                i += 1
                if Q:
                    non_dominated_fronts.append(Q)

            sorted_pop = []
            for front in non_dominated_fronts:
                for idx in front:
                    sorted_pop.append(pop_with_fitness[idx])

            return sorted_pop

        # 进行非支配排序
        sorted_pop = non_dominated_sort(combined_pop)

        # 从排序后的种群中选择前 popSize 个个体
        selected_pop = sorted_pop[:self.popSize]

        # 分离出选择后的种群、目标函数值 1 和目标函数值 2
        newPopList = [item[0] for item in selected_pop]
        newTrainErrors1 = [item[1] for item in selected_pop]
        newTrainErrors2 = [item[2] for item in selected_pop]

        self.popList = newPopList
        self.trainError1 = newTrainErrors1
        self.trainError2 = newTrainErrors2

        return newPopList, newTrainErrors1, newTrainErrors2


if __name__ == "__main__":

    start_time = datetime.datetime.now()
    print('Strat Time:', start_time)

    train_loader, TrainPatch1, TrainPatch2, TrainLabel,TestPatch1, TestPatch2, TestLabel = get_Augsburg()


    my_pop = []
    pop_acc = []
    pop_params = []
    
    x = Pop_evo(train_loader=train_loader, TestPatch1=TestPatch1, 
               TestPatch2=TestPatch2, TestLabel=TestLabel)
    
    y_errors, y_params, y_pop = x.pop_init()
    
    # 只保存最新一代，不保存所有历史记录
    filename = './log/Augsburg/Augsburg_pop.txt'
    output1 = open(filename, 'w')
    output1.write('Individuals of the first-generation population: ')
    output1.write('\n')
    output1.write(str(y_pop))
    output1.write('\n')
    output1.close()
    
    filename = './log/Augsburg/Augsburg_acc.txt'
    output2 = open(filename, 'w')
    output2.write('Initial population error: ')
    output2.write('\n')
    output2.write(str(y_errors))
    output2.write('\n')
    output2.write(str(y_params))
    output2.write('\n')
    output2.close()
    
    for i in range(30):  # 进化的代数 可调
        print("Generate {} th generation...".format(i + 1))
        _ = x.offspringGenerate()
        my_pop1, pop_acc1, pop_params1 = x.envSelect()
        my_pop.append(my_pop1)
        pop_acc.append(pop_acc1)
        pop_params.append(pop_params1)

        filename = './log/Augsburg/Augsburg_pop.txt'
        output1 = open(filename, 'a+')
        output1.write('Individuals of the %d generation population: '%(i + 1))
        output1.write('\n')
        output1.write(str(my_pop[i]))
        output1.write(' ')
        output1.write('\n')
        
      
        filename = './log/Augsburg/Augsburg_acc.txt'
        output2 = open(filename, 'a+')
        output2.write('The error of the %d generation population: '%(i + 1))
        output2.write('\n')
        output2.write(str(pop_acc[i]))
        output2.write(' ')
        output2.write('\n')
        output2.write('The parameter of the %d generation population: '%(i + 1))
        output2.write('\n')
        output2.write(str(pop_params[i]))
        output2.write(' ')
        output2.write('\n')
        output2.write('\n')
        

    output1.close()
    output2.close()
    end_time = datetime.datetime.now()
    print('End Time: ', end_time)
    
    run_time = end_time - start_time
    print('Run Time',run_time)

    filename = './log/Augsburg/Augsburg_acc.txt'
    output2 = open(filename, 'a+')
    output2.write('Run Time: ')
    output2.write('\n')
    output2.write(str(run_time))
    output2.write(' ')
    output2.write('\n')
