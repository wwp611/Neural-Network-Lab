<p align="center">
  <a href="https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/"><img src="docs/lab-overview.svg" width="100%" alt="Neural Network Lab 神经网络交互实验室。数字 7 的卷积特征图、两层全连接神经元的激活值和扩散实验的螺旋目标分布。"></a>
</p>

<p align="center"><strong>神经网络交互实验室</strong> · 改动一个像素，看看它如何影响网络的判断。</p>

<p align="center">
  <a href="https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#cnn"><b>打开 CNN</b></a>　 · 　<a href="https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#dnn"><b>打开 DNN</b></a>　 · 　<a href="https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#diffusion"><b>手写数字去噪</b></a>　 · 　<a href="https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#diffusion-particles"><b>跟踪扩散粒子</b></a>
</p>

## 同一个 7，两种判断过程

用项目自带的第一张 MNIST 样本做一次前向传播，CNN 和 DNN 都预测为 **7**。封面展示了两种模型在做出判断前算出了什么。

| 模型 | 图里有什么 | 自己试一试 |
| --- | --- | --- |
| [CNN · 卷积网络](https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#convolution-walkthrough) | 左图是原始输入和第一层的前 4 个通道。每张特征图单独归一化。 | 在笔画边缘选一个位置，切换 5 × 5 卷积核，观察同一块像素的加权和。 |
| [DNN · 全连接网络](https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#dnn) | 中图每列有 16 个神经元。两个隐藏层分别有 **8 个**和 **12 个**激活值大于零，横条越长表示该层内响应越强。 | 点选一个神经元，查看最能激活它的训练样本。它们是同一个数字，还是只共享某种笔画？ |

**再试一次**　把 7 的横画擦掉一小段。在两个页面选用相同的修改后输入，比较数字 7 的预测概率。即使最高分的类别没变，也可以回到第一层，看哪些通道已经发生变化。

## 从噪声到图像

- **[二维粒子](https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#diffusion-particles)**　选择螺旋，生成 2,000 个粒子。暂停后点选一个粒子，沿时间轴查看它在 80 步 DDIM 采样中的位置。封面右图展示的是螺旋目标分布。
- **[手写数字](https://cnn-forward-lab-mnist.awake-shark-1102.chatgpt.site/#diffusion)**　指定目标数字，更换随机种子。对照每一步的预测噪声和估计的干净图像，观察哪一步开始能认出数字。
- **动物生成**　仓库中包含动物生成界面与 WebGPU 推理代码。实时生成需要支持 WebGPU 的设备和浏览器。

## 本地运行

只需 Python 3 提供静态文件服务。模型计算在浏览器内完成，无需安装前端依赖或重新训练。

```bash
git clone https://github.com/wwp611/Neural-Network-Lab.git
cd Neural-Network-Lab
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

打开 [本地实验室](http://127.0.0.1:8000/) 或 [二维粒子实验](http://127.0.0.1:8000/#diffusion-particles)。请通过 HTTP 或 HTTPS 访问，直接双击 HTML 可能导致模型加载失败。

> [!NOTE]
> 当前仓库可用于 CNN、DNN 和二维粒子实验。图像扩散还缺少下方列出的 7 个文件。在线版可体验手写数字扩散，动物生成暂未上线。

<details>
<summary><b>图像扩散所需文件</b></summary>

| 目录 | 文件 | 用途 |
| --- | --- | --- |
| `dist/assets/mono/` | `mnist_conditional_fp32.onnx` | 手写数字去噪 |
| `dist/assets/animals/` | `model-0.bin`、`model-1.bin`、`model-2.bin` | 动物模型权重，合计约 46.5 MB |
| `dist/assets/animals/` | `trace-0.bin`、`trace-1.bin`、`trace-2.bin` | 三组预计算轨迹 |

</details>

<details>
<summary><b>源码与训练脚本</b></summary>

| 模块 | 从这里读起 |
| --- | --- |
| CNN | [卷积、池化与分类](dist/assets/workbench.js) · [逐格计算演示](dist/assets/convolution-walkthrough.js) |
| DNN | [全连接层与神经元贡献](dist/assets/dense.js) · [MNIST 训练脚本](training/train_mlp.py) |
| 二维扩散 | [采样与速度预测](dist/assets/diffusion-math.js) · [二维扩散训练脚本](training/train_diffusion.py) |
| 图像扩散 | [手写数字](dist/assets/image-diffusion.js) · [动物生成](dist/assets/animals/lab.js) |

两个训练脚本分别对应全连接网络与二维粒子模型。图像扩散模块的第三方授权说明见 [MonoDiffuse](dist/assets/mono/LICENSE.txt) 和 [动物生成模块](dist/assets/animals/LICENSE.txt)。

</details>
