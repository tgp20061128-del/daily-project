"""Day 43 (Week 7): 手写 MLP 完成分类任务。

Day42 的训练循环骨架套到真模型上：
1. nn.Module 定义模型：nn.Linear + ReLU 激活堆两层隐藏层。
2. 交叉熵损失 CrossEntropyLoss + Adam 优化器，mini-batch 训练。
3. 数据用 make_moons（两弯月牙，线性分不开），和单层线性模型对照，
   看隐藏层 + 非线性激活到底买到了什么。
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_data(n_samples: int = 1000, noise: float = 0.2, seed: int = 42):
    """生成月牙数据并切分标准化。标准化参数只用训练集算，避免泄漏。"""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split

    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    to_t = lambda a, dtype: torch.tensor(a, dtype=dtype)
    return (
        to_t(X_train, torch.float32), to_t(y_train, torch.long),
        to_t(X_test, torch.float32), to_t(y_test, torch.long),
    )


class MLP(nn.Module):
    """2 -> 16 -> 16 -> 2。最后一层输出 logits，不加 softmax：
    CrossEntropyLoss 内部已含 log_softmax，再加一遍是经典错误。"""

    def __init__(self, in_dim: int = 2, hidden: int = 16, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LinearClassifier(nn.Module):
    """对照组：只有一层 Linear，等价于逻辑回归，决策边界是直线。"""

    def __init__(self, in_dim: int = 2, num_classes: int = 2):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()  # 推理模式：关掉 Dropout/BatchNorm 的训练行为
    pred = model(X).argmax(dim=1)  # logits 最大者即预测类别
    return (pred == y).float().mean().item()


def train_model(model: nn.Module, X_train, y_train, X_test, y_test,
                epochs: int = 100, lr: float = 0.01, batch_size: int = 32,
                seed: int = 42) -> dict:
    """标准训练循环：前向 -> 损失 -> 清零 -> 反向 -> 更新。"""
    torch.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        epoch_loss, seen = 0.0, 0
        for xb, yb in loader:
            logits = model(xb)                 # 前向：(batch, 2) logits
            loss = criterion(logits, yb)       # 交叉熵
            optimizer.zero_grad()              # 清零（梯度默认累积）
            loss.backward()                    # 反向：autograd 算梯度
            optimizer.step()                   # 更新参数
            epoch_loss += loss.item() * len(xb)
            seen += len(xb)
        if epoch % 20 == 0 or epoch == epochs - 1:
            history.append({
                "epoch": epoch,
                "loss": epoch_loss / seen,
                "train_acc": accuracy(model, X_train, y_train),
                "test_acc": accuracy(model, X_test, y_test),
            })
    return {
        "history": history,
        "final_loss": history[-1]["loss"],
        "train_acc": accuracy(model, X_train, y_train),
        "test_acc": accuracy(model, X_test, y_test),
        "params": count_params(model),
    }


def run_comparison(seed: int = 42) -> dict:
    """同数据、同训练设置，只换模型结构：MLP vs 线性。"""
    X_train, y_train, X_test, y_test = make_data(seed=seed)
    torch.manual_seed(seed)
    mlp = train_model(MLP(), X_train, y_train, X_test, y_test, seed=seed)
    torch.manual_seed(seed)
    linear = train_model(LinearClassifier(), X_train, y_train, X_test, y_test, seed=seed)
    return {"mlp": mlp, "linear": linear,
            "train_size": len(X_train), "test_size": len(X_test)}


if __name__ == "__main__":
    result = run_comparison()
    for name in ("mlp", "linear"):
        r = result[name]
        print(f"{name}: params={r['params']} loss={r['final_loss']:.4f} "
              f"train_acc={r['train_acc']:.4f} test_acc={r['test_acc']:.4f}")
        for h in r["history"]:
            print(f"  epoch {h['epoch']:3d} loss={h['loss']:.4f} "
                  f"train={h['train_acc']:.3f} test={h['test_acc']:.3f}")
