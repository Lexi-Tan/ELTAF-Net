import os
import numpy as np
import torch
import shutil
import torchvision.transforms as transforms
from genotypes import Genotype, PRIMITIVES
from Model.model import NetworkHouston, NetworkMUUFL, NetworkTrento, NetworkAugsburg
import Model.model_add



def init_pop(pop_size):
    m = pop_size
    lu_list = []
    for i in range(m):
        steps = np.random.randint(2, 7)  # define the number of intermediate nodes in a cell, range(2-6)
        # print(steps)
        upper = np.zeros((2 * 2 * steps, 1))  # two type of cells, two input nodes and two operations

        n = 2  # the two input nodes
        for j in range(steps):
            upper[4 * j] = n
            upper[4 * j + 1] = len(PRIMITIVES)

            # another node connection and the corresponding operation
            upper[4 * j + 2] = n
            upper[4 * j + 3] = len(PRIMITIVES)

            n += 1
        lu = np.concatenate((np.zeros((1, 2 * 2 * steps)), upper.T))
        # print(lu)
        lu_list.append(lu)

    pop = []
    for i in range(m):
        XRRmin = lu_list[i][0, :]
        XRRmax = lu_list[i][1, :]
        # print(XRRmin + (XRRmax - XRRmin))
        p = XRRmin + (XRRmax - XRRmin) * np.random.rand(len(lu_list[i][0]))
        pop.append(p)


    return pop

def genotype(arch):
    def _parse(weights):
        # weights = np.floor(weights)
        gene = []
        for i in range(len(weights)//2):
            # variable = a if exper else b
            node = int(weights[2*i]) if weights[2*i] % 1 != 0 else int(weights[2*i]-0.1)
            op = int(weights[2*i+1]) if weights[2*i+1] % 1 != 0 else int(weights[2*i+1]-0.1)

            gene.append((PRIMITIVES[op], node))

        return gene

    gene_normal = _parse(arch)
    # gene_reduce = _parse(arch[len(arch)//2:])

    concat = range(2, 2 + len(arch) // 4)
    genotype = Genotype(
        normal=gene_normal, normal_concat=concat
        # reduce=gene_reduce, reduce_concat=concat
    )
    return genotype

# pop = init_pop(20)
# print(pop[0])
# genotype = genotype(pop[0])
# print(genotype)

def decodeHoustonLayer(C, CLASSES, arch, epoch, layer, drop_path_prob):
    node = len(arch) // 4
    model = Model.model_add.NetworkHouston(C, node, CLASSES, genotype(arch), layer)
    model = model.cuda()
    model.drop_path_prob = drop_path_prob * epoch / 100
    return model


def decodeHouston(C, CLASSES, arch, epoch, drop_path_prob):
    node = len(arch) // 4
    model = NetworkHouston(C, node, CLASSES, genotype(arch))
    model = model.cuda()
    model.drop_path_prob = drop_path_prob * epoch / 100
    return model

def decodeTrento(C, CLASSES, arch, epoch, drop_path_prob):
    node = len(arch) // 4
    model = NetworkTrento(C, node, CLASSES, genotype(arch))
    model = model.cuda()
    model.drop_path_prob = drop_path_prob * epoch / 100
    return model

def decodeMUUFL(C, CLASSES, arch, epoch, drop_path_prob):
    node = len(arch) // 4
    model = NetworkMUUFL(C, node, CLASSES, genotype(arch))
    model = model.cuda()
    model.drop_path_prob = drop_path_prob * epoch / 100
    return model

def decodeAugsburg(C, CLASSES, arch, epoch, drop_path_prob):
    node = len(arch) // 4
    model = NetworkAugsburg(C, node, CLASSES, genotype(arch))
    model = model.cuda()
    model.drop_path_prob = drop_path_prob * epoch / 100
    return model


# model = decode(32, 15, pop[0], 0, 0.3)
# print(model)

class AvgrageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


class Cutout(object):
    def __init__(self, length):
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        y = np.random.randint(h)
        x = np.random.randint(w)

        y1 = np.clip(y - self.length // 2, 0, h)
        y2 = np.clip(y + self.length // 2, 0, h)
        x1 = np.clip(x - self.length // 2, 0, w)
        x2 = np.clip(x + self.length // 2, 0, w)

        mask[y1: y2, x1: x2] = 0.
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img *= mask
        return img


def _data_transforms_cifar10(args):
    CIFAR_MEAN = [0.49139968, 0.48215827, 0.44653124]
    CIFAR_STD = [0.24703233, 0.24348505, 0.26158768]

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    if args.cutout:
        train_transform.transforms.append(Cutout(args.cutout_length))

    valid_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return train_transform, valid_transform


def _data_transforms_cifar100(args):
    CIFAR_MEAN = [0.5071, 0.4867, 0.4408]
    CIFAR_STD = [0.2675, 0.2565, 0.2761]

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    if args.cutout:
        train_transform.transforms.append(Cutout(args.cutout_length))

    valid_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return train_transform, valid_transform


def count_parameters_in_MB(model):
    return np.sum(np.prod(v.size()) for name, v in model.named_parameters() if "auxiliary" not in name) / 1e6


def save_checkpoint(state, is_best, save):
    filename = os.path.join(save, 'checkpoint.pth.tar')
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(save, 'model_best.pth.tar')
        shutil.copyfile(filename, best_filename)


def save(model, model_path):
    torch.save(model.state_dict(), model_path)


def load(model, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(model_path, map_location=str(device)))





def create_exp_dir(path, scripts_to_save=None):
    if not os.path.exists(path):
        os.mkdir(path)
    print('Experiment dir : {}'.format(path))

    if scripts_to_save is not None:
        os.mkdir(os.path.join(path, 'scripts'))
        for script in scripts_to_save:
            dst_file = os.path.join(path, 'scripts', os.path.basename(script))
            shutil.copyfile(script, dst_file)
