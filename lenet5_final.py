# -*- coding: utf-8 -*-
"""LeNet-5 源码教学分析作业完整可运行代码。

统一实验口径: MNIST, 10 epoch, batch 64, seed 42, CrossEntropyLoss, 每次只改一个设计选项。
基线配置: tanh + AvgPool2d(2,2) + Normalize(mean=0.1307, std=0.3081) + Adam(lr=0.001)。

常用命令:
  python lenet5_final.py                 # 默认运行基线 (baseline)
  python lenet5_final.py --exp relu      # 实验 3: tanh -> ReLU
  python lenet5_final.py --exp maxpool   # 实验 4: AvgPool -> MaxPool
  python lenet5_final.py --exp nonorm    # 实验 5: 去掉 Normalize
  python lenet5_final.py --exp sgd       # 实验 6: Adam -> SGD(lr=0.01, momentum=0.9)
  python lenet5_final.py --exp analyze   # 基于已有 .pth 权重运行实验 1/2/选做E 并绘图
  python lenet5_final.py --exp plot      # 仅根据 results/*.json 绘制全部对比图(无需 PyTorch)
  python lenet5_final.py --exp all       # 全流程: 5 组训练 + 分析 + 绘图 + 重建 Word 报告
"""

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "results"

EPOCHS = 10
BATCH_SIZE = 64
SEED = 42

EXPERIMENTS = {
    "baseline": ("tanh_adam", "tanh", "avg", True, "adam"),
    "relu": ("relu_adam", "relu", "avg", True, "adam"),
    "maxpool": ("maxpool_adam", "tanh", "max", True, "adam"),
    "nonorm": ("nonorm_adam", "tanh", "avg", False, "adam"),
    "sgd": ("tanh_sgd", "tanh", "avg", True, "sgd"),
}


def _import_torch():
    """延迟导入 PyTorch，使 --exp plot 在无 PyTorch 环境下也能运行。"""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    return torch, nn, optim, DataLoader, datasets, transforms


def get_device(torch):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(torch, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transform(transforms, normalize=True):
    steps = [transforms.Resize((32, 32)), transforms.ToTensor()]
    if normalize:
        steps.append(transforms.Normalize((0.1307,), (0.3081,)))
    return transforms.Compose(steps)


def build_loaders(normalize=True):
    _, _, _, DataLoader, datasets, transforms = _import_torch()
    tf = build_transform(transforms, normalize=normalize)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = datasets.MNIST(str(DATA_DIR), train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(str(DATA_DIR), train=False, download=True, transform=tf)
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False),
    )


def build_model(act="tanh", pool="avg", num_classes=10):
    torch, nn, _, _, _, _ = _import_torch()

    class LeNet5(nn.Module):
        def __init__(self):
            super().__init__()
            pool_cls = nn.AvgPool2d if pool == "avg" else nn.MaxPool2d
            self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)
            self.pool1 = pool_cls(kernel_size=2, stride=2)
            self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
            self.pool2 = pool_cls(kernel_size=2, stride=2)
            self.conv3 = nn.Conv2d(16, 120, kernel_size=5, stride=1, padding=0)
            self.fc1 = nn.Linear(120, 84)
            self.fc2 = nn.Linear(84, num_classes)
            self.act = torch.tanh if act == "tanh" else torch.relu

        def forward(self, x, verbose=False):
            records = [("input", tuple(x.shape))]
            x = self.act(self.conv1(x))
            records.append(("C1 conv1", tuple(x.shape)))
            x = self.pool1(x)
            records.append(("S2 pool1", tuple(x.shape)))
            x = self.act(self.conv2(x))
            records.append(("C3 conv2", tuple(x.shape)))
            x = self.pool2(x)
            records.append(("S4 pool2", tuple(x.shape)))
            x = self.act(self.conv3(x))
            records.append(("C5 conv3", tuple(x.shape)))
            x = x.view(x.size(0), -1)
            x = self.act(self.fc1(x))
            records.append(("F6 fc1", tuple(x.shape)))
            x = self.fc2(x)
            records.append(("output fc2", tuple(x.shape)))
            if verbose:
                for layer_name, shape in records:
                    logger.info("%-14s shape = %s", layer_name, shape)
            return x

    return LeNet5()


def run_epoch(torch, model, loader, opt, crit, device, train=True):
    """运行单个 epoch，并同时返回 batch 算术平均损失与按样本加权损失。"""
    model.train(train)
    batch_loss_sum = 0.0
    sample_loss_sum = 0.0
    n_batches = 0
    n_samples = 0
    correct = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            if train:
                loss.backward()
                opt.step()
            batch_size = y.size(0)
            loss_val = loss.item()
            batch_loss_sum += loss_val
            # CrossEntropyLoss 默认 reduction="mean"，必须乘以当前 batch 样本数后再除以总样本数
            sample_loss_sum += loss_val * batch_size
            n_batches += 1
            n_samples += batch_size
            correct += out.max(1)[1].eq(y).sum().item()
    return (
        batch_loss_sum / n_batches,
        sample_loss_sum / n_samples,
        100.0 * correct / n_samples,
    )


def _effective_train_loss(rec):
    """兼容旧版 JSON：若旧记录存在 64 倍缩小的 train_loss_sample，则回退使用 train_loss_batch。"""
    tlb = rec["train_loss_batch"]
    tls = rec.get("train_loss_sample")
    if tls and tls[0] > 0 and (tlb[0] / tls[0]) < 2.0:
        return tls
    return tlb


def plot_single_curves(name, rec):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = list(range(1, len(rec["test_loss"]) + 1))
    tr_loss = _effective_train_loss(rec)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(ep, tr_loss, marker="o", ms=3.5, label="Train Loss")
    ax[0].plot(ep, rec["test_loss"], marker="s", ms=3.5, label="Test Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].set_xticks(ep)
    ax[0].grid(alpha=0.25)
    ax[0].legend()
    ax[0].set_title(f"{name} Loss")

    ax[1].plot(ep, rec["train_acc"], marker="o", ms=3.5, label="Train Acc")
    ax[1].plot(ep, rec["test_acc"], marker="s", ms=3.5, label="Test Acc")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy (%)")
    ax[1].set_xticks(ep)
    ax[1].grid(alpha=0.25)
    ax[1].legend()
    ax[1].set_title(f"{name} Accuracy")

    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}_curves.png", dpi=140)
    plt.close(fig)


def train_run(name, act="tanh", pool="avg", norm=True, opt_name="adam", epochs=EPOCHS):
    torch, nn, optim, _, _, _ = _import_torch()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(torch, SEED)
    device = get_device(torch)
    logger.info("Running %s on device=%s ...", name, device)

    tr_loader, te_loader = build_loaders(norm)
    model = build_model(act, pool).to(device)
    crit = nn.CrossEntropyLoss()
    opt = (
        optim.Adam(model.parameters(), lr=0.001)
        if opt_name == "adam"
        else optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    )

    rec = {
        "name": name,
        "cfg": {"act": act, "pool": pool, "norm": norm, "opt": opt_name, "epochs": epochs},
        "train_loss_batch": [],
        "train_loss_sample": [],
        "test_loss": [],
        "test_loss_batch": [],
        "train_acc": [],
        "test_acc": [],
        "secs": [],
    }

    for ep in range(epochs):
        t0 = time.time()
        tl_b, tl_s, ta = run_epoch(torch, model, tr_loader, opt, crit, device, train=True)
        vl_b, vl_s, va = run_epoch(torch, model, te_loader, None, crit, device, train=False)
        rec["train_loss_batch"].append(tl_b)
        rec["train_loss_sample"].append(tl_s)
        rec["test_loss"].append(vl_s)
        rec["test_loss_batch"].append(vl_b)
        rec["train_acc"].append(ta)
        rec["test_acc"].append(va)
        rec["secs"].append(round(time.time() - t0, 1))
        logger.info(
            "[%s] epoch %d: train_loss(b)=%.4f train_loss(s)=%.4f test_loss=%.4f "
            "train_acc=%.2f%% test_acc=%.2f%% (%.1fs)",
            name, ep + 1, tl_b, tl_s, vl_s, ta, va, rec["secs"][-1],
        )

    with open(OUT_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    torch.save(model.state_dict(), OUT_DIR / f"{name}.pth")
    plot_single_curves(name, rec)
    return rec


def run_exp1_shapes():
    """实验 1：打印并保存逐层输出形状及总参数量。"""
    torch, _, _, _, _, _ = _import_torch()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model("tanh", "avg")
    model.eval()
    x = torch.randn(1, 1, 32, 32)
    lines = []
    with torch.no_grad():
        lines.append(f"{'input':<15}shape = {tuple(x.shape)}")
        x = model.act(model.conv1(x))
        lines.append(f"{'C1 conv1':<15}shape = {tuple(x.shape)}")
        x = model.pool1(x)
        lines.append(f"{'S2 pool1':<15}shape = {tuple(x.shape)}   (28->14)")
        x = model.act(model.conv2(x))
        lines.append(f"{'C3 conv2':<15}shape = {tuple(x.shape)}")
        x = model.pool2(x)
        lines.append(f"{'S4 pool2':<15}shape = {tuple(x.shape)}   (10->5)")
        x = model.act(model.conv3(x))
        lines.append(f"{'C5 conv3':<15}shape = {tuple(x.shape)}")
        x = x.view(x.size(0), -1)
        x = model.act(model.fc1(x))
        lines.append(f"{'F6 fc1':<15}shape = {tuple(x.shape)}")
        x = model.fc2(x)
        lines.append(f"{'output fc2':<15}shape = {tuple(x.shape)}")
    total_params = sum(p.numel() for p in model.parameters())
    lines.append(f"Total trainable params = {total_params}")
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "exp1_shapes.txt").write_text(text, encoding="utf-8")
    logger.info("Saved Exp 1 shapes to %s\n%s", OUT_DIR / "exp1_shapes.txt", text.strip())


def _save_fmap_grid(fmaps, nrows, ncols, title, out_path):
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.45, nrows * 1.55))
    axes_flat = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes_flat):
        ax.imshow(fmaps[i], cmap="viridis")
        ax.set_title(f"ch {i}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_exp2_feature_maps():
    """实验 2：用 forward hook 可视化 C1(6), S2(6), C3(16) 特征图。"""
    torch, _, _, _, datasets, transforms = _import_torch()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "tanh_adam.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing baseline weights: {ckpt}")

    device = get_device(torch)
    model = build_model("tanh", "avg").to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    test_ds = datasets.MNIST(
        str(DATA_DIR), train=False, download=True, transform=build_transform(transforms, True)
    )
    img, label = test_ds[0]
    feats = {}
    hooks = [
        model.conv1.register_forward_hook(lambda _m, _i, o: feats.__setitem__("C1", model.act(o).detach().cpu())),
        model.pool1.register_forward_hook(lambda _m, _i, o: feats.__setitem__("S2", o.detach().cpu())),
        model.conv2.register_forward_hook(lambda _m, _i, o: feats.__setitem__("C3", model.act(o).detach().cpu())),
    ]
    with torch.no_grad():
        model(img.unsqueeze(0).to(device))
    for h in hooks:
        h.remove()

    _save_fmap_grid(
        feats["C1"][0].numpy(), 1, 6,
        f"C1 Feature Maps (6 x 28x28, input digit {label})",
        OUT_DIR / "exp2_fmap_c1.png",
    )
    _save_fmap_grid(
        feats["S2"][0].numpy(), 1, 6,
        f"S2 Feature Maps (6 x 14x14, AvgPool 2x2, input digit {label})",
        OUT_DIR / "exp2_fmap_s2.png",
    )
    _save_fmap_grid(
        feats["C3"][0].numpy(), 2, 8,
        f"C3 Feature Maps (16 x 10x10, input digit {label})",
        OUT_DIR / "exp2_fmap_c3.png",
    )
    logger.info("Saved Exp 2 feature maps (C1, S2, C3) to %s", OUT_DIR)


def run_expE_error_analysis():
    """选做 E：生成标准混淆矩阵 (行=真实, 列=预测, 0-9 全刻度) 与错例网格图。"""
    torch, _, _, DataLoader, datasets, transforms = _import_torch()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_name, best_rec = _pick_best_run()
    ckpt = OUT_DIR / f"{best_name}.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing best-model weights: {ckpt}")

    device = get_device(torch)
    cfg = best_rec["cfg"]
    model = build_model(cfg["act"], cfg["pool"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    norm_ds = datasets.MNIST(
        str(DATA_DIR), train=False, download=True, transform=build_transform(transforms, True)
    )
    raw_ds = datasets.MNIST(
        str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(norm_ds, batch_size=256, shuffle=False)

    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            preds.append(out.max(1)[1].cpu().numpy())
            trues.append(y.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(trues, preds):
        cm[t, p] += 1

    wrong_idx = np.where(preds != trues)[0]
    n_wrong = int(len(wrong_idx))
    total = int(len(trues))

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix ({total} test samples, {n_wrong} wrong)")
    thresh = cm.max() * 0.5
    for r in range(10):
        for c in range(10):
            ax.text(
                c, r, str(cm[r, c]),
                ha="center", va="center", fontsize=8,
                color="white" if cm[r, c] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "expE_confusion.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 6, figsize=(8.5, 5.8))
    for i, ax in enumerate(axes.flat):
        if i < n_wrong:
            idx = int(wrong_idx[i])
            raw_img, t_lbl = raw_ds[idx]
            ax.imshow(raw_img.squeeze(0).numpy(), cmap="gray")
            ax.set_title(f"true {t_lbl} -> {int(preds[idx])}", fontsize=8.5)
        ax.axis("off")
    fig.suptitle(f"First 24 misclassified samples ({best_name}, best run)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "expE_wrong.png", dpi=150)
    plt.close(fig)

    pairs = [
        {"true": int(r), "pred": int(c), "count": int(cm[r, c])}
        for r in range(10)
        for c in range(10)
        if r != c and cm[r, c] > 0
    ]
    pairs.sort(key=lambda item: item["count"], reverse=True)
    first_24 = [
        {"idx": int(idx), "true": int(trues[idx]), "pred": int(preds[idx])}
        for idx in wrong_idx[:24]
    ]
    stats = {
        "total": total,
        "wrong": n_wrong,
        "acc": round(100.0 * (total - n_wrong) / total, 2),
        "convention": "row=true,col=pred",
        "top_pairs": pairs[:8],
        "first_24": first_24,
    }
    with open(OUT_DIR / "expE_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    logger.info("Saved Exp E confusion matrix, wrong samples, and stats (%d wrong)", n_wrong)


def _load_json(name):
    path = OUT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing result JSON: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_pair_compare(base, var, var_label, title_prefix, out_name):
    ep = list(range(1, len(base["test_loss"]) + 1))
    base_tr_loss = _effective_train_loss(base)
    var_tr_loss = _effective_train_loss(var)

    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.2))

    ax[0].plot(ep, base["test_loss"], color="#1f77b4", lw=2.0, marker="o", ms=3.5, label="Baseline Test Loss")
    ax[0].plot(ep, var["test_loss"], color="#ff7f0e", lw=2.0, marker="s", ms=3.5, label=f"{var_label} Test Loss")
    ax[0].plot(ep, base_tr_loss, color="#1f77b4", lw=1.4, ls="--", alpha=0.6, label="Baseline Train Loss")
    ax[0].plot(ep, var_tr_loss, color="#ff7f0e", lw=1.4, ls="--", alpha=0.6, label=f"{var_label} Train Loss")
    ax[0].set_title(f"{title_prefix}: Loss Comparison")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].set_xticks(ep)
    ax[0].grid(alpha=0.25)
    ax[0].legend(fontsize=8.5)

    ax[1].plot(ep, base["test_acc"], color="#1f77b4", lw=2.0, marker="o", ms=3.5, label="Baseline Test Acc")
    ax[1].plot(ep, var["test_acc"], color="#ff7f0e", lw=2.0, marker="s", ms=3.5, label=f"{var_label} Test Acc")
    ax[1].plot(ep, base["train_acc"], color="#1f77b4", lw=1.4, ls="--", alpha=0.6, label="Baseline Train Acc")
    ax[1].plot(ep, var["train_acc"], color="#ff7f0e", lw=1.4, ls="--", alpha=0.6, label=f"{var_label} Train Acc")
    ax[1].set_title(f"{title_prefix}: Accuracy Comparison")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy (%)")
    ax[1].set_xticks(ep)
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name, dpi=140)
    plt.close(fig)


def plot_exp8_best(best_rec, best_label="Best Run"):
    ep = list(range(1, len(best_rec["test_loss"]) + 1))
    tr_loss = _effective_train_loss(best_rec)

    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax[0].plot(ep, tr_loss, color="#1f77b4", lw=2.0, marker="o", ms=3.5, label="Train Loss")
    ax[0].plot(ep, best_rec["test_loss"], color="#ff7f0e", lw=2.0, marker="s", ms=3.5, label="Test Loss")
    ax[0].set_title(f"Best Run: {best_label} — Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].set_xticks(ep)
    ax[0].grid(alpha=0.25)
    ax[0].legend()

    ax[1].plot(ep, best_rec["train_acc"], color="#1f77b4", lw=2.0, marker="o", ms=3.5, label="Train Acc")
    ax[1].plot(ep, best_rec["test_acc"], color="#ff7f0e", lw=2.0, marker="s", ms=3.5, label="Test Acc")
    ax[1].set_title(f"Best Run: {best_label} — Accuracy")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy (%)")
    ax[1].set_xticks(ep)
    ax[1].grid(alpha=0.25)
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp8_best_curves.png", dpi=140)
    plt.close(fig)


def plot_overview_compare(recs):
    labels = [
        ("tanh_adam", "Baseline (tanh+AvgPool+Adam)"),
        ("relu_adam", "Exp 3: ReLU"),
        ("maxpool_adam", "Exp 4: MaxPool"),
        ("nonorm_adam", "Exp 5: No Normalize"),
        ("tanh_sgd", "Exp 6: SGD (m=0.9)"),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for key, label in labels:
        rec = recs[key]
        ep = list(range(1, len(rec["test_acc"]) + 1))
        ax[0].plot(ep, rec["test_loss"], marker="o", ms=3.5, lw=1.8, label=label)
        ax[1].plot(ep, rec["test_acc"], marker="o", ms=3.5, lw=1.8, label=label)

    ax[0].set_title("All 5 Runs: Test Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Test Loss")
    ax[0].set_xticks(range(1, EPOCHS + 1))
    ax[0].grid(alpha=0.25)
    ax[0].legend(fontsize=8)

    ax[1].set_title("All 5 Runs: Test Accuracy")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Test Accuracy (%)")
    ax[1].set_xticks(range(1, EPOCHS + 1))
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "compare_test_acc.png", dpi=140)
    plt.close(fig)


RUN_TITLE_LABELS = {
    "tanh_adam": "tanh+Adam (baseline)",
    "relu_adam": "ReLU (Adam)",
    "maxpool_adam": "MaxPool (Adam)",
    "nonorm_adam": "No Normalize (Adam)",
    "tanh_sgd": "SGD (m=0.9)",
}


def _pick_best_run():
    """实验 8 / 选做 E 的「最好的一次实验」：按第 10 epoch 测试准确率最高选取，并列时取测试损失更低者。"""
    names = list(RUN_TITLE_LABELS)
    recs = {name: _load_json(name) for name in names}
    best_name = max(names, key=lambda n: (recs[n]["test_acc"][-1], -recs[n]["test_loss"][-1]))
    return best_name, recs[best_name]


def plot_all_comparisons():
    """纯 matplotlib 绘图，基于 results/*.json 生成全部对比图与最佳曲线图。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recs = {name: _load_json(name) for name in ["tanh_adam", "relu_adam", "maxpool_adam", "nonorm_adam", "tanh_sgd"]}
    base = recs["tanh_adam"]

    plot_pair_compare(base, recs["relu_adam"], "ReLU", "Exp 3 (tanh vs ReLU)", "exp3_compare_relu.png")
    plot_pair_compare(base, recs["maxpool_adam"], "MaxPool", "Exp 4 (AvgPool vs MaxPool)", "exp4_compare_maxpool.png")
    plot_pair_compare(base, recs["nonorm_adam"], "No Normalize", "Exp 5 (Normalize Ablation)", "exp5_compare_nonorm.png")
    plot_pair_compare(base, recs["tanh_sgd"], "SGD(m=0.9)", "Exp 6 (Adam vs SGD)", "exp6_compare_sgd.png")
    best_name, best_rec = _pick_best_run()
    plot_exp8_best(best_rec, RUN_TITLE_LABELS[best_name])
    plot_overview_compare(recs)
    logger.info("Generated all comparison plots in %s", OUT_DIR)


def _try_rebuild_report():
    report_script = BASE_DIR / "build_report.py"
    if not report_script.exists():
        return
    try:
        import build_report
        build_report.main()
    except ImportError:
        logger.info("python-docx not installed; skipping automatic Word report rebuild.")


def main():
    ap = argparse.ArgumentParser(description="LeNet-5 源码教学分析实验脚本")
    ap.add_argument(
        "--exp",
        default="baseline",
        choices=["baseline", "relu", "maxpool", "nonorm", "sgd", "analyze", "plot", "all"],
        help="选择运行的实验或分析任务 (默认: baseline)",
    )
    args = ap.parse_args()

    if args.exp in EXPERIMENTS:
        name, act, pool, norm, opt_name = EXPERIMENTS[args.exp]
        train_run(name, act, pool, norm, opt_name)
    elif args.exp == "plot":
        plot_all_comparisons()
    elif args.exp == "analyze":
        run_exp1_shapes()
        run_exp2_feature_maps()
        run_expE_error_analysis()
        plot_all_comparisons()
    elif args.exp == "all":
        for key in ["baseline", "relu", "maxpool", "nonorm", "sgd"]:
            name, act, pool, norm, opt_name = EXPERIMENTS[key]
            train_run(name, act, pool, norm, opt_name)
        run_exp1_shapes()
        run_exp2_feature_maps()
        run_expE_error_analysis()
        plot_all_comparisons()
        _try_rebuild_report()
    logger.info("Done (%s).", args.exp)


if __name__ == "__main__":
    main()
