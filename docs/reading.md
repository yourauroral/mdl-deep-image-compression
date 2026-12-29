# 从图像压缩到生成模型的阅读路线

如果下一步要做 [CC-MDLM](../future.md)，先读第一节的六篇。遇到具体问题再查后面的专题。
文中的论文链接是阅读入口，正式引用前请核对作者、发表版本和编号。

## 1. 先读六篇，写清分组编解码协议

| 顺序 | 论文 | 读完应该能回答 |
|---|---|---|
| 1 | Austin 等，[D3PM](https://arxiv.org/abs/2107.03006) | 吸收态如何让离散像素变成掩码？ |
| 2 | Sahoo 等，[Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) | 随机时间下的 masked CE 为什么需要加权？ |
| 3 | Hoogeboom 等，[Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037) | 重点读压缩部分。一次预测一组符号时，编码器和解码器各自知道什么？ |
| 4 | Chang 等，[MaskGIT](https://arxiv.org/abs/2202.04200) | 依置信度揭示图像 token 时，哪些决策需要解码端复现？ |
| 5 | Kingma 等，[Variational Diffusion Models](https://arxiv.org/abs/2107.00630) | 变分界与真实对数似然之间的差距从何而来？ |
| 6 | Delétang 等，[Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) | 如何将条件概率交给算术编码器，并按实际输出计费？ |

**读后练习**　取六个 token，分成三组。写出每组前向的输入、输出分布和上下文更新时间，
再对照[组内概率冻结测试](../tests/test_grouped_codec.py)。如果同一组内第二个 token 可以依赖第一个，推理需要多做什么？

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

## 3. 图像建模与离散生成

| 主题 | 推荐顺序 | 对照实验 |
|---|---|---|
| 像素条件分布 | PixelRNN / PixelCNN → Gated PixelCNN → PixelCNN++ → [PixelSNAIL](https://arxiv.org/abs/1712.09763) | 对照 RGB 通道顺序和 DMoL 输出头 |
| 注意力与像素序列 | [Image Transformer](https://arxiv.org/abs/1802.05751) → [Sparse Transformer](https://arxiv.org/abs/1904.10509) → iGPT | 固定输入域与预测顺序，比较感受野、计算量和 bpd |
| 学习式无损压缩 | [L3C](https://arxiv.org/abs/1811.12817)、[IDF](https://arxiv.org/abs/1905.07376)、[IDF++](https://arxiv.org/abs/2006.12459) | 查明多尺度条件与整数变换如何保证可逆 |
| 多尺度生成 | VAR 的 next-scale prediction、Cascaded Diffusion Models | 给中间尺度单独计费，检验缩略图能否降低总码长 |
| 掩码与顺序 | BERT、XLNet、[Argmax Flows and Multinomial Diffusion](https://arxiv.org/abs/2102.05379) | 比较随机掩码、排列分解和吸收态转移 |
| 离散扩散目标 | Shi 等的 [MD4](https://arxiv.org/abs/2406.04329)、[SEDD](https://arxiv.org/abs/2310.16834)、RADD | 分清条件概率、分布比值与训练下界 |
| 分组与迭代生成 | Improved DDPM、MaskGIT、Token-Critic、Muse | 区分噪声日程、采样排序与无损解码顺序 |
| 高分辨率计算 | Axial Attention、Sparse Transformer、Longformer、BigBird | 比较行列、固定块和局部加全局注意力，检验 CDF 一致性 |

对比图像生成质量和压缩指标前，读 Theis 等的 [A Note on the Evaluation of Generative Models](https://arxiv.org/abs/1511.01844)。
学习式有损压缩可从 Ballé 等的 hyperprior 和 Mentzer 等的 [HiFiC](https://arxiv.org/abs/2006.09965) 入手，
重点看固定码率下重建误差与感知质量的取舍。

## 4. 从扩散到流匹配

1. **连续扩散**　先读 [DDPM](https://arxiv.org/abs/2006.11239) 的训练目标，再读 [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456)。
   画出从干净样本到噪声的路径，标明模型在每一步预测什么。
2. **流匹配**　配合 MIT 6.S184 的概率路径和向量场部分，读 [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
   与 [Rectified Flow](https://arxiv.org/abs/2209.03003)。先在二维点集上拟合速度场，改变积分步数，记录误差和函数调用次数。
3. **条件图像生成**　读 Peebles、Xie 的 [DiT](https://arxiv.org/abs/2212.09748) 和 He 等的 [MAE](https://arxiv.org/abs/2111.06377)。
   分别考察条件注入和可见图块的选择，再设计从缩略图恢复图像的对照实验。
4. **连续采样加速**　对照 DPM-Solver、DPM-Solver++、DPM-Solver-v3 和 Analytic-DPM。
   比较同等函数调用次数下的采样误差。分组算术解码还要保证每个整数 CDF 可复现。
5. **离散流**　对读 Gat 等的 [Discrete Flow Matching](https://arxiv.org/abs/2407.15595)
   和 Campbell 等的 [Generative Flows on Discrete State-Spaces](https://arxiv.org/abs/2402.04997)，检查离散状态如何转移、概率如何归一化。

辅助材料可按需选读 Lilian Weng 的 *What are Diffusion Models?*、Sander Dieleman 的 *Diffusion language models* 与 *Diffusion models are autoencoders*、
Yang Song 的 score-based 讲解、Hugging Face 的 *The Annotated Diffusion Model* 以及 Matt Mahoney 的 *Data Compression Explained*。

## 5. 更好的压缩能否带来更好的表征

[探针理论与实验设计](../theory.md)集中整理了线性表征假说、逐层探针、MDL probing 与干预实验。
先看 iGPT 的中层表征，再读 Hewitt、Liang 的控制任务和 Voita、Titov 的 MDL probing。
对照[本项目的探针结果](experiments.md)，区分类别信息是否容易线性提取，以及模型在预测像素时是否真的使用了它。

| 延伸问题 | 阅读线索 |
|---|---|
| 压缩与泛化之间有哪些经验证据？ | Sutskever 的 *An Observation on Generalization*、Huang 等的 [Compression Represents Intelligence Linearly](https://arxiv.org/abs/2404.09937) |
| “智能即压缩”隐含哪些假设？ | Legg、Hutter 的 [Universal Intelligence](https://arxiv.org/abs/0712.3329)、Hutter Prize、Ted Chiang 的 *ChatGPT Is a Blurry JPEG of the Web* |
| 高似然样本是否满足任务要求？ | Holtzman 等的 [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)、Gudibande 等的 [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717) |
| 固定深度和中间计算步骤有什么关系？ | Merrill、Sabharwal 的 *Saturated Transformers are Constant-Depth Threshold Circuits*，再读 Feng 等与 Li 等关于中间推理步骤的工作，留意精度和模型假设 |
| 如何用其他目标学习或采样？ | LeCun 的 *A Path Towards Autonomous Machine Intelligence*、Bengio 等的 [GFlowNet Foundations](https://arxiv.org/abs/2111.09266) |
| 计算的物理约束有哪些？ | Mézard、Montanari 的 *Information, Physics, and Computation*，Zdeborová、Krzakala 的统计物理综述，Aaronson 的 *NP-complete Problems and Physical Reality*，Bonifaci 等的 *Physarum can compute shortest paths* |

## 6. 待核对的研究线索

以下保留为检索词。查阅原文和复现实验后，再决定是否用于正式比较。

- **块间自回归与块内扩散**　Block Diffusion、LLaDA。查明分组顺序、各轮输入以及是否提供实际无损编码证据。
- **离散扩散蒸馏**　SDTT、Di4C。核对目标函数与步数减少后的似然变化。
- **工程对照**　ts_zip、cmix、NNCP。确认原始数据域、模型是否预共享，以及是否统计完整文件大小。
