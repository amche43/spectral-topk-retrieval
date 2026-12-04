# 图扩散检索的区域谱残差核验

Regional Spectral Residual Certification for Graph Diffusion Retrieval

面向固定图库的图热扩散重排原型。使用逐图残差和区域上界核验完整扩散前十，查询相关的对角证书减少回退。名单内外区间严格分离时直接返回，其余走切比雪夫回退。回退后可精算少量节点系数供后续查询复用。

[中文论文 PDF](paper/thesis.pdf) · [LaTeX 源码](paper/main.tex) · [实验原始记录](results/) · [复现和数据来源](REPRODUCIBILITY.md)

## 逐图基线

Revisited Oxford 与 Revisited Paris 各 70 条查询，192 维缓存，固定扩散时间为 64。逐图界与统一界使用同一离线信息。

| 对照 | 牛津 | 巴黎 |
|---|---:|---:|
| 使用最大逐图系数的统一界，提前返回 | 44/70 | 0/70 |
| 逐图误差界，提前返回 | **64/70** | **35/70** |
| Qdrant + 切比雪夫重排，平均时延 | 5.253 ms | 5.537 ms |
| Qdrant + 逐图核验，平均时延 | **3.226 ms** | **4.478 ms** |

140 条查询的最终前十集合均与高精度热扩散参考一致。Qdrant 测试从缓存的图像向量开始，包含本机 HTTP、召回和重排。原生 HNSW 时延分别为 2.556 ms 和 2.279 ms，采用直接向量近邻评分。巴黎逐图核验的 P95 为 6.844 ms，高于切比雪夫对照的 6.452 ms。结论范围是指定图扩散评分下的前十集合，集合内顺序及人工相关性属于其他指标。

论文表格采用首次记录的数值。发布前用仓库代码重新运行逐图界和 Qdrant 对测，提前返回数和前十集合一致性均复现，耗时有波动。两次运行可在 [实验记录](results/) 中对照。

## 短程补充实验

短程扩散（t=4）使牛津的原始前十相关比例由 73.00% 升至 77.00%，巴黎由 97.57% 降至 97.14%。四阶截断本身在两地出现了 13 条和 25 条错选。每图缓存 32 个尾项系数时，限额局部路径直接修复其中 6 条和 7 条，其余错误经切比雪夫续算修复。补算或续算后的全部前十集合均与高精度参考一致。

短程补测比较局部补算、按查询起始候选读取缓存的倒排补算，以及更频繁检查停止条件的切比雪夫。论文附录 B 报告质量、延迟、吞吐、缓存容量和分差核验的对照结果。

## 自适应传播补测

沿当前有信号的图节点传播，活跃边变多时切换到全图稀疏矩阵乘法。短程路径也可以丢弃影响较小的传播量，用剩余误差界确定前十。六万张 MNIST 实图的短程重排从 7.796 ms 降至 6.549 ms，32 条查询的前十集合均与参考一致。更小图库和更长扩散的收益较弱。完整对照与数据说明见 [补充实验报告](FRONTIER_EXPERIMENT.md)。

## 区域、对角证书与按需构建

[区域核验](REGIONAL_EXPERIMENT.md) 与 [同内存预算对照](COMPETITIVENESS_EXPERIMENT.md) 在同一 192 维缓存下衡量整块排除和回退的作用。[对角证书](RESIDUAL_DIAGONAL_EXPERIMENT.md) 在巴黎将直接放行从 35/70 提升到 68/70，Qdrant 单并发请求均值从 4.40 ms 降到 2.74 ms。两套区域证书该轮使用相同索引内存。

[因果回放](CAUSAL_DIAGONAL_EXPERIMENT.md) 中两库分别实际精算 337 和 347 个节点，重复访问时达到全量构建的放行数。[不同照片验证](VIEW_TRANSFER_EXPERIMENT.md) 中，以同组的其他照片预热，两库均放行 53 条从未提交给该索引的查询照片。测量区分预热成本、测试时延和粗索引冷启动。十万图构建已核查部分步骤，完整认证系统仍待实测。

## 快速运行

使用 Python 3.12。从仓库根目录执行。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python graph_fetch_revisitop.py
python graph_retrieval_adaptive_audit.py row-bound
```

Qdrant 与 COLMAP 复现依赖第三方软件或公开素材，版本、下载地址和命令见 [复现说明](REPRODUCIBILITY.md)。分钟级离线依赖和毫秒级在线指标应分别报告。原始记录中除系统实验外，其余时延以脚本所列的计算范围为准。

## 仓库内容

| 路径 | 作用 |
|---|---|
| `paper/` | A4 中文论文、LaTeX 源文件和图表生成脚本 |
| `graph_numerics.py` | 切比雪夫与普通、移位逆 Krylov 求解 |
| `graph_retrieval_adaptive_audit.py` | 逐图界、谱统一界、尺度选择和缓存诊断 |
| `graph_qdrant_system_audit.py` | 启动临时本机 Qdrant，测量向量检索加重排 |
| `graph_boundary_refinement.py` | 短程尾项缓存、选择性补算和跨城干扰图库 |
| `graph_spectral_boundary_audit.py` | 零阶投影、多项式逐图界、分差界与扩容对照 |
| `graph_qdrant_boundary_audit.py` | 短程检索质量及单、四并发系统基准 |
| `graph_frontier_audit.py` | 按活跃边切换、带误差预算的传播和规模测试 |
| `graph_sfm_pair_audit.py` | 等配对预算的 COLMAP 稀疏重建 |
| `results/` | 原始日志和论文主要数字 CSV |
| `tests/` | 可直接运行的数值回归测试 |

图像、模型权重和第三方可执行文件由各发布方提供，仓库仅包含代码、论文与实验输出。引用数据集与基线时请使用论文参考文献中列出的原始工作。
