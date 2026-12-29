# CC-iGPT 实验记录

这里保留训练过程、诊断实验和影响后续设计的工程经验。
正式比较使用单个 `best.pth`、关闭测试时增强（TTA）的 [teacher-forced 评测](../results/formal/README.md)。
CC-MDLM 的待验证假设见[研究计划](../future.md)。

## 训练与历史对照

### CIFAR-10

| 记录 | R-only v1 | R-only v2 |
|---|---:|---:|
| fine 层数 / 宽度 / 注意力头数 | 24 / 512 / 8 | 32 / 448 / 7 |
| 前馈层宽度 | 1,376 | 1,216 |
| 训练轮数 | 100 | 200 |
| 每卡批大小 × 梯度累积步数 | 64 × 2 | 48 × 3 |
| warmup 轮数 / 最低学习率比例 | 3 / 0 | 5 / 0.05 |
| SWA 起始轮 / EMA 衰减 | 90 / 0.9995 | 170 / 0.9998 |
| 末轮训练 bpd | 2.6294 | 2.5023 |
| 训练期间最低验证 bpd | 2.9038（第 100 轮） | 2.8312（第 196 轮） |
| 数据来源 | [配置](../configs/ccigpt_cifar10_s_rgb_ronly.yaml) · [CSV](../figures/training_curves_v1.csv) | [配置](../configs/ccigpt_cifar10_s_rgb_ronly_v2.yaml) · [CSV](../figures/training_curves_v2.csv) |

两版共用 R-only coarse 分支。v2 总计 82,949,441 个参数，同时调整了深宽、训练轮数和学习率计划。
这些变化共同影响验证结果，单独估计网络深度的贡献还需要等预算对照。

v2 的 CSV 有 198 条记录，缺少第 135、136 轮。训练曲线使用已有观测，空白验证值表示该行没有记录。
[曲线图](../figures/CC-iGPT-R-only-training-curves.png) · [TeX 源文件](../figures/training_curves_v2.tex) · [绘图函数](../scripts/render_report_figures.py)

[历史集成对照](../figures/ensemble_compare.tex)记录了不同评测设置下的结果。

- v1 的最佳权重加水平翻转 TTA 为 2.9035 bpd。
- v2 的 SWA（第 170–200 轮）为 2.8276 bpd，EMA 为 2.8301 bpd，均来自训练期间验证。
- v2 的 best、SWA、EMA 三成员概率混合加 TTA 为 2.8296 bpd，每图需要六次前向。
- v2 [正式单模型重评](../results/formal/cifar10/teacher_forced.json)为 2.8328 bpd，覆盖 10,000 张测试图。

### ImageNet64

[训练配置](../configs/ccigpt_imagenet64_v1.yaml)沿用 v2 的网络深宽。分辨率翻倍后，fine 序列从 3,072 增至 12,288 个 token。
每卡批大小降为 12，梯度累积 6 步，4 卡有效批大小为 288。

[12 轮训练曲线](../figures/imagenet64_training_curves.tex)记录了末轮 train 3.4124、val 3.4810、EMA 3.4807、SWA 3.4811 bpd。
历史三成员集成加 TTA 为 3.4800 bpd。[正式单模型重评](../results/formal/imagenet64/teacher_forced.json)为 3.4812 bpd，覆盖 49,999 张验证图。

## 真实文件能否解码

[逐步编解码器](../src/mdlic/codec/sequential.py)先传 coarse，再用解出的量化 token 重建 fine 的条件。
两条 AR 流各自的首 token 按 8 bit 计入。训练对两流的平均损失等权相加，评测按各流的实际符号数累加码长。

下表只统计已逐像素验证的样本，各列单位均为 bpd。每行的模型 NLL、算术载荷与文件大小来自同一批图。

| 子集与原始记录 | 样本数 | 逐步模型 NLL | 量化 CDF NLL | 算术载荷 | 字节打包后 | 完整文件 |
|---|---:|---:|---:|---:|---:|---:|
| [CIFAR-10](../results/formal/cifar10/sequential_roundtrip.json) | 2 | 2.7029 | 2.7068 | 2.7074 | 2.7109 | 8.0703 |
| [ImageNet64](../results/formal/imagenet64/sequential_roundtrip.json) | 1 | 3.1548 | 3.1595 | 3.1597 | 3.1602 | 4.5000 |

CIFAR-10 的两个文件平均每图有 2,058 字节的容器开销。小图上，文件头、元数据和校验和占比很高。
报告文件大小时需保留这些开销，不能把子集均值外推到全量评测。

### 一次前向编码为何会失步

早期 Demo 用一次 teacher-forced 前向生成全部编码分布，解码器则逐 token 前向。
在 GPU 上，两条路径的 logits 最大绝对差曾达到 `3.8e-5`。
微小误差就可能让某个符号的整数累计频数发生变化，后续解码会沿着错误前缀继续。

现在 `encode_sequence_iter` 和 `decode_sequence_iter` 共用 `logits_from_tokens`，
每步使用相同前缀和清零的后缀。解码后核对预处理像素的 SHA-256。
[容器测试](../tests/test_mdlc_container.py)检查文件损坏和身份不匹配，[模型往返测试](../tests/test_codec_model_roundtrip.py)验证实际解码。

## 未采用的方案

- **DMoL 输出头**　2026 年 4–5 月做过六次尝试，依次排查初始化、尺度偏置、优化器、精度、通道耦合与像素坐标。
  最后一次对齐到 `[-1, 1]` 后，约 80M 参数的主网 fine CE 仍停在每个子像素 10 nat 以上。
  小模型上的数值检查未能预测大模型的训练表现。通道依赖重复建模和 sigmoid 饱和仍是待验证解释，后续实验沿用 256 类 softmax。
- **其他早期探索**　MSPA、YCbCr 前端、logit soft-capping、Gaussian label smoothing、滑窗注意力和 MTP 头均未进入最终配置。
  现有记录不足以逐项量化收益，若重新尝试应单独做受控实验。
- **融合线性层与交叉熵**　在 H800、BF16、词表大小 256 的诊断配置下，`fused_linear_ce` 前向加反向耗时 26.622 ms，
  PyTorch 对照为 23.439 ms。训练采用 `fused_ce_zloss`。[前向](../results/formal/profiling/h800_forward_roofline.txt)与
  [前向加反向](../results/formal/profiling/h800_backward.txt)的各项加速比算术平均为 10.38× 和 3.93×，端到端训练速度需单独测量。

## 下游任务能说明什么

[线性探针](../scripts/linear_probe.py)用训练集内的分层验证集选层，再用完整训练集重训分类器。
以下 v3 结果使用五个分类器种子，预训练权重保持冻结。

| 设置 | 所选层 | CIFAR-10 测试准确率 |
|---|---:|---:|
| [原生 32×32，启用 coarse 条件](../results/formal/cifar10/linear_probe_v3_with_ctx.json) | 18 | 78.558% |
| [同一权重，关闭 coarse 条件](../results/formal/cifar10/linear_probe_v3_no_coarse_ctx.json) | 15 | 70.010% |
| [ImageNet64 权重，输入放大到 64×64](../results/formal/imagenet64/linear_probe_transfer_v3.csv) | 18 | 72.656% |

前两行衡量提取特征时能否使用 coarse 条件。要估计该分支对预训练的因果影响，还需匹配预算重新训练。
第三行改变了预训练数据和输入分辨率。ImageNet64 原生 1,000 类探针还需要带标签的数据与对应评测入口。
更多实验设计见[表征分析](../theory.md)。

[图像补全](../scripts/complete_image.py)同时使用整图缩略图和已保留的像素前缀。
若要研究只凭上半图补全下半图，需要限制生成缩略图时可见的像素。
