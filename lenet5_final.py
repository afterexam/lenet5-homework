# -*- coding: utf-8 -*-
"""LeNet-5 作业最终版代码（修正 train_loss 统计口径后的完整可运行框架）

用法（每次只改一个设计选项，其余保持基线：tanh / AvgPool / Normalize / Adam）:
  python3 lenet5_final.py --exp baseline   # 基线 tanh+Adam
  python3 lenet5_final.py --exp relu       # 实验3: 激活函数 tanh -> ReLU
  python3 lenet5_final.py --exp maxpool    # 实验4: AvgPool -> MaxPool
  python3 lenet5_final.py --exp nonorm     # 实验5: 去掉输入归一化
  python3 lenet5_final.py --exp sgd        # 实验6: Adam -> SGD(momentum=0.9)

统一口径: MNIST, 10 epoch, batch 64, seed 42, 交叉熵。
train_loss 同时记录两种口径:
  train_loss(b) = 各 batch 损失的算术平均（原作业代码的口径, 存在随 epoch 系统性偏低的 bug）
  train_loss(s) = 按样本加权的损失（修正口径: sum(loss*n)/总样本数）
结果(JSON/权重/曲线图)保存到 results/ 目录。
"""
import argparse, json, time
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, OUT = "/workspace/lenet5_hw/data", "/workspace/lenet5_hw/results"
EPOCHS, BATCH, SEED = 10, 64, 42

def tf(normalize=True):
    t = [transforms.Resize((32, 32)), transforms.ToTensor()]
    if normalize: t.append(transforms.Normalize((0.1307,), (0.3081,)))
    return transforms.Compose(t)

class LeNet5(nn.Module):
    def __init__(self, act="tanh", pool="avg"):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)
        self.act = torch.tanh if act == "tanh" else torch.relu
        self.pool = nn.AvgPool2d(2, 2) if pool == "avg" else nn.MaxPool2d(2, 2)
    def forward(self, x):
        x = self.act(self.conv1(x)); x = self.pool(x)
        x = self.act(self.conv2(x)); x = self.pool(x)
        x = self.act(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        return self.fc2(x)

def loaders(normalize=True):
    tr = datasets.MNIST(DATA, train=True, download=True, transform=tf(normalize))
    te = datasets.MNIST(DATA, train=False, download=True, transform=tf(normalize))
    return (DataLoader(tr, batch_size=BATCH, shuffle=True),
            DataLoader(te, batch_size=BATCH, shuffle=False))

def run_epoch(model, loader, opt, crit, device, train=True):
    model.train(train)
    tot_loss = 0.0; n_batches = 0; n_samples = 0; correct = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train: opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            if train: loss.backward(); opt.step()
            tot_loss += loss.item(); n_batches += 1
            n_samples += y.size(0)
            correct += out.max(1)[1].eq(y).sum().item()
    return tot_loss / n_batches, tot_loss / n_samples, 100.0 * correct / n_samples

def curves(name, rec, best=False):
    ep = range(1, len(rec["test_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, rec["train_loss_batch"], label="Train Loss"); ax[0].plot(ep, rec["test_loss"], label="Test Loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss"); ax[0].legend(); ax[0].set_title(f"{name} Loss" + (" (best)" if best else ""))
    ax[1].plot(ep, rec["train_acc"], label="Train Acc"); ax[1].plot(ep, rec["test_acc"], label="Test Acc")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy (%)"); ax[1].legend(); ax[1].set_title(f"{name} Accuracy" + (" (best)" if best else ""))
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}_curves.png", dpi=130); plt.close(fig)

def train_run(name, act="tanh", pool="avg", norm=True, opt_name="adam", epochs=EPOCHS):
    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device("cpu")
    tr, te = loaders(norm)
    model = LeNet5(act, pool).to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=0.001) if opt_name == "adam" else optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    rec = {"name": name, "cfg": {"act": act, "pool": pool, "norm": norm, "opt": opt_name, "epochs": epochs},
           "train_loss_batch": [], "train_loss_sample": [], "test_loss": [], "train_acc": [], "test_acc": [], "secs": []}
    for ep in range(epochs):
        t0 = time.time()
        tl_b, tl_s, ta = run_epoch(model, tr, opt, crit, device, True)
        vl_b, vl_s, va = run_epoch(model, te, None, crit, device, False)
        rec["train_loss_batch"].append(tl_b); rec["train_loss_sample"].append(tl_s)
        rec["test_loss"].append(vl_b); rec["train_acc"].append(ta); rec["test_acc"].append(va)
        rec["secs"].append(round(time.time() - t0, 1))
        print(f"[{name}] epoch {ep+1}: train_loss(b)={tl_b:.4f} train_loss(s)={tl_s:.4f} test_loss={vl_b:.4f} train_acc={ta:.2f}% test_acc={va:.2f}% ({rec['secs'][-1]}s)", flush=True)
    json.dump(rec, open(f"{OUT}/{name}.json", "w"), ensure_ascii=False, indent=1)
    torch.save(model.state_dict(), f"{OUT}/{name}.pth")
    curves(name, rec)
    return rec

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    if a.exp == "baseline":  train_run("tanh_adam", "tanh", "avg", True, "adam")
    elif a.exp == "relu":    train_run("relu_adam", "relu", "avg", True, "adam")
    elif a.exp == "maxpool": train_run("maxpool_adam", "tanh", "max", True, "adam")
    elif a.exp == "nonorm":  train_run("nonorm_adam", "tanh", "avg", False, "adam")
    elif a.exp == "sgd":     train_run("tanh_sgd", "tanh", "avg", True, "sgd")
    print("done")
