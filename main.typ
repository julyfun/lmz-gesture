#set page(paper: "us-letter")
#set heading(numbering: "1.a")
#set par(justify: true, leading: 0.65em)

#set page(header: align(right)[
  手势识别实验报告 - Mingzhu Li
], numbering: "1")
#set text(size: 12pt, font: ("Times New Roman", "SimSun"))

#import "@preview/codly:1.3.0": *
#import "@preview/codly-languages:0.1.1": *
#show: codly-init.with()
#codly(languages: codly-languages)

#align(center, text(17pt)[
  #set block(spacing: 2em)
  *基于卷积神经网络的手势识别实验* \ \
  姓名：李明珠 \ \
  学号：523021910236 \ \
  日期：2026/1/10
])

#show raw.where(lang: "python"): set text(size: 8pt)

= 引言

手势识别作为计算机视觉领域的重要研究方向，在智能交互、虚拟现实等应用中具有广泛前景。本研究采用卷积神经网络（CNN）对石头剪刀布手势进行分类识别，通过对比不同优化策略的效果，探索提升模型泛化能力的方法。实验结果表明，数据增强技术能够有效缓解过拟合问题，显著提升模型在测试集上的表现。

= 数据集

本研究使用公开的手势识别数据集，包含石头（rock）、剪刀（scissors）、布（paper）三类手势图像。训练集共包含 2520 张图像，每类 840 张；测试集共包含 372 张图像，每类 124 张。所有图像均为 RGB 格式的 PNG 文件，经过预处理统一调整为 224×224 像素。

训练集与测试集采用不同的数据采集条件，确保了测试集能够有效评估模型的泛化能力。数据集按类别组织在独立目录中，便于数据加载和标签管理。

= 方法

== 特征提取

本研究采用卷积神经网络进行特征提取与分类。网络架构包含三层卷积层，每层后接批归一化（Batch Normalization）和最大池化操作。具体而言，第一层卷积输出 32 个特征图，第二层输出 64 个特征图，第三层输出 128 个特征图，卷积核大小均为 3×3，填充为 1 以保持空间维度。每层卷积后使用 2×2 最大池化进行下采样。

卷积特征经过展平后输入全连接层，第一层全连接层包含 512 个神经元，使用 ReLU 激活函数和 0.5 的 Dropout 进行正则化；第二层全连接层输出 3 个类别的分类结果。网络总参数量适中，适合中等规模数据集的训练。

#figure(
  image("comparison.png", width: 90%),
  caption: [不同优化策略下的测试准确率对比]
)

== 训练策略

模型使用 Adam 优化器进行训练，初始学习率设置为 0.001，批大小为 32。损失函数采用交叉熵损失。为探索不同优化策略的效果，本研究设计了以下实验配置：

*基线模型*（baseline）：不使用任何数据增强或正则化技术，直接训练 10 个 epoch。

*数据增强*（augment）：在训练时应用随机水平翻转（概率 0.5）、随机旋转（±15 度）、颜色抖动（亮度与对比度各 0.2）和随机平移（10%）等变换，增加训练数据的多样性。

*卷积层 Dropout*（conv-dropout）：在每层卷积特征后添加 0.2 的 Dropout，增强卷积层的正则化效果。

*权重衰减*（weight-decay）：在优化器中添加 L2 正则化项，权重衰减系数为 0.0001。

*学习率调度*（scheduler）：使用 StepLR 调度器，每 10 个 epoch 将学习率降低为原来的 0.1 倍。

*验证集早停*（early-stop）：将训练集的 20% 划分为验证集，当验证集准确率连续 5 轮不提升时提前停止训练。

所有实验均设置随机种子为 42，确保结果的可复现性。训练过程中每轮结束后在测试集上评估模型性能，记录测试准确率。

= 实验结果

== 性能对比

#let box-img(img, width, radius) = {
  box(
    image(img, width: width),
    radius: radius,
    clip: true,
  )
}

#figure(
  grid(
    columns: (1fr, 1fr),
    rows: auto,
    gutter: 3pt,
    grid.cell(box-img("aug.png", 90%, 12pt)),
    grid.cell(box-img("0.png", 90%, 12pt)),
  ),
  caption: [左: 数据增强策略的训练曲线；右: 基线模型的训练曲线],
  supplement: [图],
)

实验结果显示，不同优化策略对模型性能产生了显著影响。基线模型在训练集上达到 99.44% 的准确率，但在测试集上仅为 78.49%，存在明显的过拟合现象。训练过程中测试准确率稳定在 77-78% 之间，未能进一步提升。

数据增强策略表现最为优异，测试准确率从初始的 67.47% 逐步提升至 94.62%，相比基线模型提升了约 16 个百分点。训练曲线显示模型学习过程稳定，未出现明显的过拟合迹象。这一结果表明，通过增加训练数据的多样性，模型能够学习到更具泛化能力的特征表示。

#figure(
  grid(
    columns: (1fr, 1fr),
    rows: auto,
    gutter: 3pt,
    grid.cell(box-img("conv.png", 90%, 12pt)),
    grid.cell(box-img("weight.png", 90%, 12pt)),
  ),
  caption: [左: 卷积层 Dropout 策略的训练曲线；右: 权重衰减策略的训练曲线],
  supplement: [图],
)

其他优化策略的效果则不尽如人意。如图 2 所示，卷积层 Dropout 策略导致测试准确率下降至 72.58%，训练曲线显示模型性能在早期达到峰值后开始下降，可能由于过度正则化限制了模型的表达能力。权重衰减策略的测试准确率为 75.0%，略低于基线模型，训练曲线显示准确率在 75% 附近波动，未能实现有效提升。学习率调度策略的测试准确率为 74.73%，验证集早停策略在第 7 轮提前终止训练，最终测试准确率为 71.24%，均未能超越基线性能，说明这些超参数设置可能不够优化，或需要与其他策略组合使用才能发挥效果。

== 过拟合分析

基线模型在训练集和测试集上的性能差异揭示了严重的过拟合问题。训练集准确率高达 99.44%，而测试集准确率仅为 78.49%，差距超过 20 个百分点。这种现象表明模型过度记忆了训练数据的特定模式，未能学习到通用的特征表示。

数据增强通过引入随机变换，迫使模型学习对几何变换和光照变化具有不变性的特征，从而有效缓解了过拟合问题。训练过程中，增强后的数据虽然增加了学习难度，但提升了模型的泛化能力，最终在测试集上取得了优异的性能。

= 结论

本研究通过对比实验验证了不同优化策略对手势识别模型性能的影响。实验结果表明，数据增强是最有效的优化方法，能够显著提升模型的泛化能力，将测试准确率从 78.49% 提升至 94.62%。其他正则化技术在本实验的超参数设置下未能带来性能提升，可能需要进一步调优。

未来工作可以探索组合多种优化策略的效果，例如同时使用数据增强、权重衰减和学习率调度，或调整各策略的超参数以获得更好的性能。此外，可以尝试更复杂的网络架构或迁移学习技术，进一步提升模型的识别准确率。

= 附录：主要代码实现

```python
# 三层卷积神经网络
class GestureCNN(nn.Module):
    def __init__(self, num_classes=3, conv_dropout=False):
        super(GestureCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.conv_dropout = nn.Dropout(0.2) if conv_dropout else None
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        if self.conv_dropout:
            x = self.conv_dropout(x)
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        if self.conv_dropout:
            x = self.conv_dropout(x)
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        if self.conv_dropout:
            x = self.conv_dropout(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 训练函数支持早停、学习率调度、验证集评估、测试集评估等功能
def train(model, train_loader, criterion, optimizer, device, epochs, val_loader=None, scheduler=None, early_stop_patience=None, test_loader=None, eval_interval=None):
    model.train()
    best_val_acc = 0.0
    patience_counter = 0
    test_results = []
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
        train_acc = 100*correct/total
        print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%', end='')
        should_stop = False
        if val_loader:
            val_acc = evaluate(model, val_loader, device, verbose=False)
            print(f', Val Acc: {val_acc:.2f}%')
            if scheduler:
                scheduler.step(val_acc)
            if early_stop_patience:
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stop_patience:
                        print(f'Early stopping at epoch {epoch+1}')
                        should_stop = True
        else:
            print()
        if scheduler and not val_loader:
            scheduler.step()
        if test_loader and eval_interval is not None:
            if eval_interval == 0:
                if epoch == epochs - 1 or should_stop:
                    test_acc = evaluate(model, test_loader, device, verbose=False)
                    test_results.append((epoch + 1, test_acc))
                    print(f', Test Acc: {test_acc:.2f}%')
            elif (epoch + 1) % eval_interval == 0:
                test_acc = evaluate(model, test_loader, device, verbose=False)
                test_results.append((epoch + 1, test_acc))
                print(f', Test Acc: {test_acc:.2f}%')
        if should_stop:
            break
    return test_results
```
