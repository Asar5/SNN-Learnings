import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import snntorch as snn


train = datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor())
test = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())

train_dl = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True)
test_dl = torch.utils.data.DataLoader(test, batch_size=256, shuffle=True)

ann = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 256, bias=False),
    nn.ReLU(),
    nn.Linear(256, 10, bias=False),
)

opt = torch.optim.Adam(ann.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    for x, y in train_dl:
        opt.zero_grad()
        loss = loss_fn(ann(x), y)
        loss.backward()
        opt.step()
    print("Epoch:", epoch + 1, "Loss:", loss.item())

def ann_accuracy():
    correct = total = 0
    with torch.no_grad():
        for x, y in test_dl:
            correct += (ann(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total

baseline = ann_accuracy()

print("ANN accuracy:", baseline)
# convert to Snn

acts = {}
def hook(name):
    def f(m, inp, out): acts[name] = max(acts.get(name, 0), out.max().item())
    return f
ann[2].register_forward_hook(hook("relu1"))   # the ReLU layer

with torch.no_grad():
    for x, _ in test_dl: ann(x)
print(acts)     # e.g. {"relu1": 7.3}

fc1 = nn.Linear(784, 256, bias=False)
fc2 = nn.Linear(256, 10, bias=False)

lif1 = snn.Leaky(beta=1.0, threshold=1.0, reset_mechanism="subtract")
lif2 = snn.Leaky(beta=1.0, threshold=1.0, reset_mechanism="subtract")

lam = acts['relu1']

with torch.no_grad():
    fc1.weight.copy_(ann[1].weight/lam)
    fc2.weight.copy_(ann[3].weight*lam)

def snn_accuracy(T):
    correct = total = 0
    with torch.no_grad():
        for x, y in test_dl:
            x = x.flatten(1)
            mem1, mem2 = lif1.init_leaky(), lif2.init_leaky()
            acc_out = 0
            for t in range(T):
                spk1, mem1 =  lif1(fc1(x), mem1)
                cur2 = fc2(spk1)
                acc_out = acc_out + cur2
                # _, mem2 = lif2(cur2, mem2)
            correct += (acc_out.argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total

for T in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    print(T, snn_accuracy(T))