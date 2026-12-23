# Day 42 笔记：PyTorch 张量 + 自动求导

计划表第7周周一（2027-01-11）：PyTorch、MLP、训练流程 — PyTorch张量+自动求导。
代码：notebooks/day42_pytorch.py，测试：tests/test_day42.py（10 个）。

## 一句话

张量就是能进计算图的 numpy 数组；autograd 就是 PyTorch 帮你把链式法则全算好，你只管写前向，backward() 一调，梯度自动出现在 .grad 里。

## 张量

创建：torch.tensor（从列表）、zeros/ones（占位）、arange（序列）、linspace（等分区间）、randn（随机，记得 manual_seed 固定种子）。

形状：reshape 换形状元素总数不变；.T 转置；squeeze 去掉长度 1 的维度，unsqueeze 加一维。形状错是 PyTorch 第一大报错来源，先 print(x.shape) 再想别的。

广播：两个张量形状不同也能运算，规则是从最右维度对齐，每维要么相等、要么有一边是 1（被复制）或缺失。(2,3)+(3,) 里 (3,) 被复制成两行；(2,1)+(1,3) 两个方向各复制一次得 (2,3)。广播不真的复制内存，只是逻辑上重复。

索引：和 numpy 一样，a[0] 第一行，a[:,1] 第二列，a[a>3] 布尔索引挑元素。

两个乘法别混：@ 是矩阵乘法（行乘列求和），* 是逐元素乘。a=[[1,2,3],[4,5,6]] 时 a@a.T=[[14,32],[32,77]]，a*a=[[1,4,9],[16,25,36]]。

## 自动求导 autograd

给张量设 requires_grad=True，它参与的每步运算都会被记进计算图。最后对标量 loss 调 backward()，PyTorch 沿图反向用链式法则算出每个参数的梯度，写进 .grad。

例子：$y = x^2 + 3x$，$x=2$ 时 $y=10$，$\frac{dy}{dx} = 2x + 3 = 7$。代码里 x.grad 就是 7.0，不用手推。

向量版：$loss = \sum_i (w_i x_i)^2$，$\frac{\partial loss}{\partial w_i} = 2 w_i x_i^2$。实测 autograd 梯度 [2.0, 1.0, 24.0] 与手算逐位一致。

三个规矩：
- 梯度默认累积：不清零连 backward 两次，.grad 变两倍（实测 6→12）。训练循环每步必须 zero_()，或用 optimizer.zero_grad()。
- 更新参数要放在 torch.no_grad() 里，不然更新这步也进计算图，越滚越大还报错。
- backward() 默认只能调一次，图用完就释放；推理时用 no_grad 省内存省时间。

## 梯度下降拟合直线（实测数字）

目标 $y = 2x + 1$，50 个无噪声点，$w,b$ 从 0 出发，损失 MSE：

$$L = \frac{1}{N}\sum_{i=1}^{N}(w x_i + b - y_i)^2$$

手算梯度：$\frac{\partial L}{\partial w} = \frac{2}{N}\sum (wx_i+b-y_i)x_i$，$\frac{\partial L}{\partial b} = \frac{2}{N}\sum (wx_i+b-y_i)$。

学习率 0.05、200 步后：autograd 版 $w=1.9983,\ b=1.0000$，loss 从 2.3878 降到 0.000001；手算梯度版结果逐位相同。这证明 autograd 梯度可信，以后模型再大也不用手推。

训练循环骨架（以后所有深度学习都套这个）：

1. 前向：pred = model(x)，loss = 损失函数(pred, y)
2. 清零：optimizer.zero_grad()
3. 反向：loss.backward()
4. 更新：optimizer.step()

## 面试问答

问：autograd 原理是什么？
答：动态计算图 + 反向模式自动微分。前向时记录每步运算和输入，backward 时从 loss 出发按链式法则逐层回传梯度。动态图指图是运行时边算边建的，改结构不用重编译，这是 PyTorch 比早期 TensorFlow 好调试的原因。

问：为什么梯度要清零？
答：.grad 是累加语义，为的是支持梯度累积（小显存模拟大 batch）。不清零，下一步梯度混着上一步的，更新方向就错了。

问：广播规则？
答：从尾部维度对齐，每维相等或一方为 1 或缺失则可广播，否则报错。(3,1) 和 (1,4) 广播成 (3,4)。

问：@ 和 * 区别？
答：@ 矩阵乘法，要求前者列数等于后者行数；* 逐元素乘，要求可广播。神经网络的线性层是 @，门控、注意力缩放是 *。

问：requires_grad 的张量为什么不能直接 .numpy()？
答：它连着计算图，先 .detach() 断开再转。detach 出来的张量和原张量共享数据但不记梯度。

问：学习率太大会怎样？
答：步子跨过最低点来回震荡甚至发散，loss 不降反升。太小则收敛慢。本例 lr=0.05 合适，换数据尺度要重调，这也是为什么要做特征标准化。

## 明天 Day43 预告

手写 MLP 完成分类任务：nn.Module、nn.Linear、激活函数、交叉熵，把今天的训练循环骨架套到真模型上。
