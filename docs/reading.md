# CC-iGPT 阅读路线

围绕三个问题阅读论文。双尺度模型怎样预测像素，算术编码器怎样把预测变成比特，模型学到的表征能否用于分类？
文中的论文链接是阅读入口，正式引用前请核对作者、发表版本和编号。

## 1. 从论文到代码

| 论文 | 阅读重点 | 项目入口 |
|---|---|---|
| Chen 等，*Generative Pretraining from Pixels* | 图像序列的下一 token 预测和中层表征 | [iGPT 骨干](../src/mdlic/models/igpt.py) |
| van den Oord 等，*Conditional Image Generation with PixelCNN Decoders* | 将条件信息加入像素预测的隐藏状态 | [双尺度条件注入](../src/mdlic/models/cc_igpt.py) |
| Tian 等，*Visual Autoregressive Modeling* | 对比逐尺度预测与本项目独立传输缩略图的方式 | [双流码长计算](../src/mdlic/rate.py) |
| Delétang 等，[Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) | 模型如何为算术编码提供逐步条件概率 | [逐 token 编解码](../src/mdlic/codec/sequential.py) |
| Witten、Neal、Cleary，*Arithmetic Coding for Data Compression* | 区间更新、整数频数与终止比特 | [算术编码器](../src/mdlic/codec/arithmetic.py) |

**读后练习**　从[文件往返记录](../results/formal/cifar10/sequential_roundtrip.json)取一张图，
对照模型 NLL、量化 CDF NLL、算术载荷和完整文件位数。解释为什么每条流还要单独计算首 token 的 8 bit。

## 2. 交叉熵、MDL 与实际码长

- **信源编码**　Shannon 的 *A Mathematical Theory of Communication* 与 Cover、Thomas 的 *Elements of Information Theory*。
  先区分熵、交叉熵和 KL 散度。给定真实分布 $p$ 和编码分布 $q$，理想期望码长为 $H(p)+D_{\mathrm{KL}}(p\Vert q)$，对数以 2 为底。
- **模型的代价**　Rissanen 的 *Modeling by Shortest Data Description*、Grünwald 的 [MDL 教程](https://arxiv.org/abs/math/0406077)
  和 Blier、Ollivier 的 *The Description Length of Deep Learning Models*。比较预共享模型下的数据码长和还需传模型的两部编码。
- **单个对象的复杂度**　Shen、Uspensky、Vereshchagin 的 *Kolmogorov Complexity and Algorithmic Randomness*。
  从可计算描述和算法随机性理解压缩极限。算术编码实验仍需用概率、条件熵和交叉熵来分析。
- **隐变量编码**　从 Hinton、van Camp 的 *Keeping Neural Networks Simple by Minimizing the Description Length of the Weights*
  到 [VAE](https://arxiv.org/abs/1312.6114) 与 [Bits-Back with ANS](https://arxiv.org/abs/1901.04866)。
  分清首条消息所需的初始比特，以及后续消息如何摊销这部分成本。
- **实际实现**　对照 [Bit-Swap](https://arxiv.org/abs/1905.06845)、[HiLLoC](https://arxiv.org/abs/1912.09953)
  和本项目的[算术编码器](../src/mdlic/codec/arithmetic.py)。分开计算频数量化、终止、字节补齐和元数据的代价。

## 3. 图像建模与无损压缩

| 主题 | 推荐顺序 | 对照实验 |
|---|---|---|
| 像素条件分布 | PixelRNN / PixelCNN → Gated PixelCNN → PixelCNN++ → [PixelSNAIL](https://arxiv.org/abs/1712.09763) | 对照 RGB 通道顺序和 DMoL 输出头 |
| 注意力与像素序列 | [Image Transformer](https://arxiv.org/abs/1802.05751) → [Sparse Transformer](https://arxiv.org/abs/1904.10509) → iGPT | 固定输入域与预测顺序，比较感受野、计算量和 bpd |
| 学习式无损压缩 | [L3C](https://arxiv.org/abs/1811.12817)、[IDF](https://arxiv.org/abs/1905.07376)、[IDF++](https://arxiv.org/abs/2006.12459) | 查明多尺度条件与整数变换如何保证可逆 |
| 多尺度预测 | Multi-Scale PixelCNN、Subscale Pixel Networks、VAR | 把条件信息单独计费，检查缩略图能否降低总码长 |
| 计算效率 | FlashAttention、FlashAttention-2 | 比较片上存储、数据搬运和不同序列长度下的耗时 |

对比图像生成质量和压缩指标前，读 Theis 等的 [A Note on the Evaluation of Generative Models](https://arxiv.org/abs/1511.01844)。
算术编码的实现细节还可参考 Matt Mahoney 的 *Data Compression Explained*。

## 4. 更好的压缩能否带来更好的表征

先看 iGPT 的中层表征，再读 Hewitt、Liang 的控制任务和 Voita、Titov 的 MDL probing。
对照[本项目的探针结果](experiments.md)，区分类别信息是否容易线性提取，以及模型在预测像素时是否真的使用了它。

| 延伸问题 | 阅读线索 |
|---|---|
| 压缩与泛化之间有哪些经验证据？ | Sutskever 的 *An Observation on Generalization*、Huang 等的 [Compression Represents Intelligence Linearly](https://arxiv.org/abs/2404.09937) |
| “智能即压缩”隐含哪些假设？ | Legg、Hutter 的 [Universal Intelligence](https://arxiv.org/abs/0712.3329)、Hutter Prize、Ted Chiang 的 *ChatGPT Is a Blurry JPEG of the Web* |
| 高似然样本是否满足任务要求？ | Holtzman 等的 [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)、Gudibande 等的 [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717) |
