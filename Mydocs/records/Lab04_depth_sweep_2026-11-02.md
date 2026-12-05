# Lab04 模型深度、KV Cache 与 CPU/GPU 性能

日期：2026-11-02。学习者提出“增加层数观察变化，是否值得做并写入简历”的问题。本轮由助手扩展脚手架、执行首轮测量和核对数据；不将这些代码记作学习者独立实现。后续目标是学习者能复现、解释曲线，并围绕证据完成一项个人改造。

## 问题与控制变量

比较固定宽度下，增加 Decoder Block 数对 CPU/GPU、开启/关闭缓存的 forward 时间和逻辑缓存容量有何影响。不能预设“层数越多，GPU 一定反超 CPU”。深度增加也会增加 GPU 算子调用数量。

| 项目 | 条件 |
| --- | --- |
| 变化的模型因素 | layers=2、4、8、16 |
| 模型宽度 | hidden=64，intermediate=128 |
| Attention | manual，Q heads=4，KV heads=2，head_dim=16 |
| 输入 | batch=1，prompt=128，预测步骤=32，所有深度使用相同 token IDs/hash |
| 精度与状态 | float32，eval，inference_mode，dropout=0 |
| 环境 | Python 3.9.18，PyTorch 2.1.0+cu121，Transformers 4.44.2；CPU 单线程，GPU RTX 4060 8 GiB |
| 测量 | 每条件预热 3 次、正式 7 次；cache on/off 交替；CPU/GPU 顺序执行并跨深度交替设备顺序 |
| 范围 | 随机初始化的固定 token forward，不含分词、采样或服务请求 |

相同深度的 CPU/GPU 使用完全相同初始化权重。不同深度是不同模型，权重 hash 可以不同；不比较这些模型的语言质量。8 层实验模型仍为 hidden=64，区别于项目默认 8 层、hidden=768 的模型。

## 工具与复现

探针新增 `--layers` 参数，默认仍为 2，并拒绝非正层数。新增 [run_depth_sweep.py](../labs/run_depth_sweep.py) 按配置先验证、后计时，检查输入路径与同层 CPU/GPU 的源码、权重、软件版本一致，以及实际缓存字节数。

```powershell
$depthLabPython = 'D:\miniconda\envs\minimind-cuda-lab\Scripts\python.exe'
& $depthLabPython 'D:\project\Myminimind\Mydocs\labs\run_depth_sweep.py' --output-dir 'D:\project\Myminimind\Mydocs\records\my_depth_sweep'
& $depthLabPython 'D:\project\Myminimind\Mydocs\labs\plot_depth_sweep.py' 'D:\project\Myminimind\Mydocs\records\my_depth_sweep\summary.json'
```

当前环境依赖和解释器来源见 [GPU 环境记录](Lab04_GPU_2026-11-02.md)。复现时使用新的输出目录，保留本轮原始数据。

首轮保存目录：[depth_sweep_2026-11-02](depth_sweep_2026-11-02/)。包含 8 份正确性报告、8 份性能报告、[汇总 JSON](depth_sweep_2026-11-02/summary.json)、[汇总 CSV](depth_sweep_2026-11-02/summary.csv)、PNG 和 SVG。每份性能报告保存全部 14 次正式试验。

## 正确性与核对

CPU/GPU 共 8 个“深度×设备”组合的缓存数值一致性、形状/容量、未来信息隔离检查全部通过，最大绝对误差不超过 `1.20e-6`。每个组合均在性能测量前验证。检查脚本语法通过；所有性能中位数已从原始重复值重算，与汇总一致。

GPU 测量在阶段边界等待 CUDA 完成；测量包括 forward 循环的 Python/主机调用开销。沿用原探针，在两边都只计算最后位置的 LM head 输出，避免输出头口径不同。未修改模型执行路径、修复隐式同步或更换 attention 后端。

## 首轮结果

总 forward 时间单位 ms；数字为 7 次正式试验的中位数。缓存大小为实际持久 K/V 数据，开启缓存时最终长度 159。

| 层数 | CPU 关闭缓存 | CPU 开启缓存 | GPU 关闭缓存 | GPU 开启缓存 | K/V 容量 KiB |
| --- | --- | --- | --- | --- | --- |
| 2 | 115.24 | 46.40 | 78.21 | 78.88 | 79.5 |
| 4 | 177.81 | 44.23 | 142.93 | 137.08 | 159.0 |
| 8 | 345.39 | 85.82 | 284.61 | 271.93 | 318.0 |
| 16 | 787.62 | 187.39 | 549.16 | 524.09 | 636.0 |

![深度与 forward 时间](depth_sweep_2026-11-02/depth_sweep.png)

线表示中位数，阴影为本轮 min–max，不是置信区间。可导出 [SVG](depth_sweep_2026-11-02/depth_sweep.svg)。

| 层数 | CPU 开启缓存 min–max，ms | GPU 开启缓存 min–max，ms |
| --- | --- | --- |
| 2 | 23.07–50.27 | 70.87–84.84 |
| 4 | 41.48–48.89 | 130.64–142.06 |
| 8 | 82.10–92.06 | 258.75–295.47 |
| 16 | 169.35–200.98 | 503.21–544.79 |

## 能得出什么

1. 固定 hidden=64、batch=1 时，开启缓存的 GPU 在全部四个深度仍慢于同配置 CPU。增加深度并未在本轮产生缓存路径的设备性能交点；结论不推广到其他宽度、batch、精度或 attention 后端。
2. 整体上层数增加会增加时间，但不能说耗时严格成比例。本次 2 层 CPU 波动明显，开启缓存的中位数反而略高于 4 层；两者范围重叠。这不是“更深模型更快”的证据，也不删掉该点来美化曲线。
3. 固定其他容量因素时，缓存数据量严格与层数成正比：每层为 `2×1×159×2×16×4=40,704 bytes`。从 2 层到 16 层，缓存从 79.5 KiB 到 636 KiB，恰好 8 倍。整个进程显存和临时内存不必遵循同一关系。
4. GPU 的 cache on/off 中位数相差较小且原始范围存在重叠；本轮不报告稳定的显著缓存加速。CPU on/off 的差异明显。不能由此推出 KV Cache 对实际大模型 GPU 推理无用。

## 下一项有价值的工作

保留“GPU 算子调用及同步开销占较大比例”为待量化的解释。现有代码每轮有 `if self.freqs_cos[0,0] == 0` 的设备张量 Python 判断，也有动态 `torch.cat`。先用一次 profiler 定位其中一项，再做单项改造，验证正确性和同条件性能，才能形成从观察、定位到改进的完整证据。

若要回答“更大的矩阵能否改善 GPU 利用率”，另做固定层数的宽度或 batch 实验。不要在本次深度扫描中同时改变 hidden=64→768，否则无法把差异归因于层数。

## 简历口径

这个实验适合作为“MiniMind 推理数值验证与缓存优化”项目中的性能分析部分。学习者完成复现并能解释设计、曲线、波动和限制后，可使用如下表述，并补充个人具体贡献：

> 基于 MiniMind 复现 CPU/GPU 推理基准，控制模型宽度与输入负载，对 2/4/8/16 层及 KV Cache 开关进行对照；验证缓存计算数值一致性，分析模型深度对 forward 延迟和 KV 容量的影响，保留环境、原始重复值与可复现报告。

当前工具由助手提供、首轮由助手执行，不使用“独立实现该基准”表述。后续自行扩展、定位或修复哪一项，就具体写哪一项；“优化/提升 X%”需要来自个人改动前后的稳定对照，而不是 CPU/GPU 或缓存开关之间最大的差值。
