"""Day 42 (Week 7): PyTorch 张量 + 自动求导。

三件事：
1. 张量：创建 / 形状变换 / 广播 / 索引——和 numpy 像，但能进计算图。
2. autograd：requires_grad 的张量参与运算后，backward() 自动算梯度。
3. 梯度下降拟合直线 y = 2x + 1：只用 autograd 的梯度更新参数，
   并和手算梯度对照，验证 autograd 没算错。
"""
import torch


def tensor_basics() -> dict:
    """张量创建、形状、广播、索引的基本操作，返回可断言的结果。"""
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # shape (2, 3)
    zeros = torch.zeros(2, 3)
    ones = torch.ones(3)
    arange = torch.arange(6, dtype=torch.float32)  # [0..5]

    reshaped = arange.reshape(2, 3)          # 形状变换，元素总数不变
    transposed = a.T                          # 转置 (3, 2)
    squeezed = torch.zeros(1, 3, 1).squeeze()  # 去掉长度为 1 的维度 -> (3,)
    unsqueezed = ones.unsqueeze(0)            # 加一维 -> (1, 3)

    # 广播：(2,3) + (3,) 时，(3,) 被自动复制成 (2,3) 再逐元素相加
    broadcasted = a + torch.tensor([10.0, 20.0, 30.0])
    # 广播：(2,1) + (1,3) -> (2,3)，两个方向各复制一次
    outer = torch.tensor([[1.0], [2.0]]) + torch.tensor([[10.0, 20.0, 30.0]])

    # 索引与切片，和 numpy 一致
    row = a[0]              # 第一行 [1,2,3]
    col = a[:, 1]           # 第二列 [2,5]
    mask_pick = a[a > 3]    # 布尔索引 -> [4,5,6]

    # 矩阵乘法 @ 与逐元素乘 * 不是一回事
    matmul = a @ transposed           # (2,3)@(3,2) -> (2,2)
    elementwise = a * a               # 逐元素平方

    return {
        "a": a, "zeros": zeros, "ones": ones, "arange": arange,
        "reshaped": reshaped, "transposed": transposed,
        "squeezed": squeezed, "unsqueezed": unsqueezed,
        "broadcasted": broadcasted, "outer": outer,
        "row": row, "col": col, "mask_pick": mask_pick,
        "matmul": matmul, "elementwise": elementwise,
    }


def autograd_demo() -> dict:
    """标量函数求导：y = x^2 + 3x 在 x=2 处，dy/dx = 2x+3 = 7。"""
    x = torch.tensor(2.0, requires_grad=True)
    y = x ** 2 + 3 * x
    y.backward()  # 反向传播，梯度写进 x.grad
    return {"x": x.item(), "y": y.item(), "grad": x.grad.item()}


def autograd_vector_demo() -> dict:
    """向量求导：loss = sum((w*x)^2)，d loss/d w_i = 2 * w_i * x_i^2。"""
    w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    x = torch.tensor([1.0, 0.5, 2.0])
    loss = ((w * x) ** 2).sum()
    loss.backward()
    hand = 2 * w.detach() * x ** 2  # 手算对照
    return {"loss": loss.item(), "grad": w.grad.clone(), "hand": hand}


def fit_line_autograd(steps: int = 200, lr: float = 0.05) -> dict:
    """梯度下降拟合 y = 2x + 1（无噪声数据），只用 autograd 梯度。

    参数 w、b 从 0 出发，loss = MSE。每步：清零梯度 -> backward -> 更新。
    返回最终 w、b、loss 和梯度累积演示所需的中间量。
    """
    torch.manual_seed(42)
    x = torch.linspace(-1, 1, 50)
    y_true = 2 * x + 1
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    losses = []
    for _ in range(steps):
        pred = w * x + b
        loss = ((pred - y_true) ** 2).mean()
        losses.append(loss.item())
        loss.backward()
        with torch.no_grad():  # 更新参数不能进计算图
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()  # 梯度默认累积，不清零下一步就错了
        b.grad.zero_()
    return {"w": w.item(), "b": b.item(), "loss_first": losses[0],
            "loss_last": losses[-1], "steps": steps}


def fit_line_hand_grad(steps: int = 200, lr: float = 0.05) -> dict:
    """同一拟合，但梯度手算：loss=MSE 时
    dL/dw = (2/N) * sum((pred-y) * x)，dL/db = (2/N) * sum(pred-y)。
    结果应与 autograd 版一致——这是验证 autograd 的对照组。
    """
    x = torch.linspace(-1, 1, 50)
    y_true = 2 * x + 1
    w, b = 0.0, 0.0
    n = len(x)
    for _ in range(steps):
        err = (w * x + b) - y_true
        grad_w = (2 / n) * (err * x).sum().item()
        grad_b = (2 / n) * err.sum().item()
        w -= lr * grad_w
        b -= lr * grad_b
    return {"w": w, "b": b}


def grad_accumulation_demo() -> dict:
    """梯度累积：不清零连 backward 两次，grad 变成两倍。"""
    x = torch.tensor(3.0, requires_grad=True)
    (x ** 2).backward()   # grad = 2x = 6
    first = x.grad.item()
    (x ** 2).backward()   # 不清零，再加 6
    second = x.grad.item()
    x.grad.zero_()
    (x ** 2).backward()
    third = x.grad.item()
    return {"first": first, "second": second, "after_zero": third}


if __name__ == "__main__":
    print("torch", torch.__version__)
    t = tensor_basics()
    print("a shape", tuple(t["a"].shape), "broadcasted", t["broadcasted"].tolist())
    print("matmul", t["matmul"].tolist())
    print("autograd y=x^2+3x @x=2:", autograd_demo())
    v = autograd_vector_demo()
    print("vector loss", v["loss"], "grad", v["grad"].tolist(), "hand", v["hand"].tolist())
    auto = fit_line_autograd()
    hand = fit_line_hand_grad()
    print(f"fit autograd: w={auto['w']:.4f} b={auto['b']:.4f} "
          f"loss {auto['loss_first']:.4f} -> {auto['loss_last']:.6f}")
    print(f"fit hand-grad: w={hand['w']:.4f} b={hand['b']:.4f}")
    print("grad accumulation:", grad_accumulation_demo())
