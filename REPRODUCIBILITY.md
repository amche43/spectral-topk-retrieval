# 复现说明

## 核心实验

记录环境为 Windows 11、Intel Core i5-12400、Python 3.12.10、NumPy 2.3.3、SciPy 1.18.1。在运行 Python 前，用 PowerShell 设置以下线程数。Linux 可使用 `export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`。

```powershell
$env:OPENBLAS_NUM_THREADS='4'
$env:OMP_NUM_THREADS='4'
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python graph_fetch_revisitop.py
python graph_retrieval_adaptive_audit.py row-bound
python graph_retrieval_adaptive_audit.py certificate
python graph_retrieval_adaptive_audit.py route
python graph_retrieval_adaptive_audit.py cache-sensitivity
```

`graph_fetch_revisitop.py` 从 [RevisitOP](https://cmp.felk.cvut.cz/revisitop/) 读取作者发布的四个 MATLAB 文件，共约 84 MiB。若已有完整文件，将下表中的四个文件放入 `.graph_revisitop/` 或 `SPECTRAL_REVISIT_DATA` 指定的目录。下载脚本会自动按这个名称保存。SHA-256 对应论文使用的字节版本。

| 文件 | SHA-256 |
|---|---|
| `gnd_roxford5k.verified.mat` | `7954f7c9d8036840531fb1d82b28e169c7619312fb7816cd74152137b53ee7bc` |
| `gnd_rparis6k.verified.mat` | `62fc4174d96291156fcde0703757c8ceb6f865bda27daf3ee7b38b9c04a8aaf9` |
| `roxford5k_resnet_rsfm120k_gem.verified.mat` | `469b19362b171ce0acec6882a378f46544a2e9f225bcc55df2fe84a2bbb14667` |
| `rparis6k_resnet_rsfm120k_gem.verified.mat` | `b82b7bb3c839de467c916e572aa9006b4196affd76af7ba9a111efba4f431fc7` |

将 BLAS 线程数设为 1，可比较逐查询移位逆和离线复用两组原始时延。用于判断论文方法是否正确的是逐查询输出集合、通过数、图与缓存参数，而非本机耗时完全一致。脚本内的高精度参考以保守系数截断计算，并包含独立指数算法抽查。

```bash
python graph_retrieval_shift_audit.py
python graph_retrieval_shift_audit.py --shared-spectral
```

## Qdrant 服务

下载 [Qdrant v1.20.3 官方发布](https://github.com/qdrant/qdrant/releases/tag/v1.20.3)。在 Windows 上，可以把官方的 `qdrant-x86_64-pc-windows-msvc.zip` 放在 `.graph_qdrant/qdrant.zip`。也可设置 `SPECTRAL_QDRANT_BIN` 为解压后的本机二进制绝对路径。已用 Windows 版的 SHA-256 为 `209ccb4f18e78d3b04f8b180658a6b9977261f4745a0f2bafc1425fe400c99b5`。脚本选择本机临时端口，启动独立临时实例，状态只写入临时子目录，运行结束时关闭实例。

```bash
python graph_qdrant_system_audit.py
```

## 短程补充验证

共享上面的数据、线程数和相似图规则。核心数值实验额外使用独立的 `scipy.sparse.linalg.expm_multiply` 复核全部短程查询。

```bash
python graph_boundary_refinement.py --time 4 --repeats 15
python graph_boundary_refinement.py --time 4 --width 64 --repeats 9
python graph_boundary_refinement.py --time 4 --depth 0 --repeats 9
python graph_boundary_refinement.py --time 4 --depth 2 --repeats 15
python graph_boundary_refinement.py --time 4 --pooled --width 64 --repeats 7
python graph_spectral_boundary_audit.py
python graph_qdrant_boundary_audit.py --repeats 12
python graph_qdrant_boundary_audit.py --repeats 12 --width 64
```

Qdrant 短程脚本记录本机单并发和四并发的请求分位数及吞吐量。每种查询和方法在每个档位运行相同次数。汇总只包含向量请求与后续重排，结果文件以 `review-` 开头。合库模式把另一城市的现有公开图库作为干扰样本，沿用原始标注和查询，不能作为独立数据集。

## COLMAP 稀疏重建

```bash
python -m pip install -r requirements-sfm.txt
python graph_sfm_pair_audit.py
python graph_sfm_pair_audit.py --overlap-control
```

在执行前将下列公开文件保存到 `.graph_sfm/`，或用 `SPECTRAL_SFM_DATA` 指定其它目录。

| 本地文件名 | 原始来源 | SHA-256 |
|---|---|---|
| `sceaux.zip` | [OpenMVG SceauxCastle 源照片 ZIP](https://codeload.github.com/openMVG/ImageDataset_SceauxCastle/zip/refs/heads/master) | `025c22263eba001dd41d2f3bbce11a35491f5ea9cd0f59a8321204c6d9f3757a` |
| `south-building.zip` | [COLMAP South Building](https://github.com/colmap/colmap/releases/download/3.11.1/south-building.zip) | `d210016bd2de20936a5f02b87fd38a76bf0440c42d045231218372cf9db9a7a1` |
| `gerrard-hall.zip` | [COLMAP Gerrard Hall](https://github.com/colmap/colmap/releases/download/3.11.1/gerrard-hall.zip) | `58db914f54da5c39c0938121a30e50b7f665281f6bc6f597a93579a1ec616268` |
| `model.safetensors` | [DINOv2-small 官方模型](https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors) | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |

也可以用 `SPECTRAL_DINO_WEIGHTS` 指定单独的本地权重路径。South Building 与 Gerrard Hall 原始文件共约 1.4 GB，实验只提取抽取的照片和参考稀疏模型。重建使用 CPU 和冻结特征。不同 COLMAP 编译与求解器版本可能在临界配对上略有差异。

## 自适应传播补测

建议先将 `OPENBLAS_NUM_THREADS` 与 `OMP_NUM_THREADS` 均置为 2，如上文的环境变量方式。运行以下命令即可逐档复现，程序限制为最多 101,835 节点、64 条查询和 5 次重复。

```bash
python graph_frontier_audit.py --queries 32 --repeats 3
python graph_frontier_audit.py --copies 9 --queries 32 --repeats 3 --bridges 2048 --bridge-weight 1
python graph_frontier_audit.py --mnist path/to/mnist --queries 32 --repeats 3
```

MNIST 路径应包含 [训练图像](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) 与 [测试图像](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz)，程序按官方文件的 SHA-256 和 IDX 头校验数据。两份文件合计约 11.6 MB，不需要下载标签或模型。

运行记录见 `results/frontier-scale.txt`、`results/frontier-dense-bridges.txt` 和 `results/frontier-mnist.txt`。

## 回退上限及预算强度

沿用上述数据目录和两线程设置。两个 MNIST 查询组各有 32 条且互不重合。

```bash
python graph_replay_audit.py --mnist path/to/mnist --repeats 7
python graph_replay_audit.py --mnist path/to/mnist --heldout --repeats 7
python graph_replay_audit.py --copies 1 5 9 --times 16 --repeats 5
python graph_replay_audit.py --mnist path/to/mnist --sweep --repeats 5
python graph_replay_audit.py --mnist path/to/mnist --heldout --sweep --repeats 5
```

记录保存于 `results/replay-*.txt`。反事实列仅从总时延扣除实测回退时延。

## 区域核验与局部热核

区域比较沿用主库与开头的数据目录配置，线程数设为 2。独立局部热核对照额外依赖 Numba 0.68.1 和 llvmlite 0.50.0，可在复现虚拟环境内安装。

```bash
python graph_regional_audit.py --repeats 7
python graph_regional_audit.py --leaf-size 256
python -m pip install numba==0.68.1 llvmlite==0.50.0
python graph_local_heat_audit.py
python graph_local_heat_audit.py --mnist path/to/mnist
python graph_replay_audit.py --mnist path/to/mnist --heldout --times 16 --profile
```

日志保存于 `results/regional-*.txt`。请分别查看无分析器时延和函数级分析记录。区域实验与局部热核实验使用不同扩散时间，方法比较应限定于各自的同配置组。

## 分层联合界与区域评分上限

沿用同一数据目录和两线程设置。计时从已有查询种子开始，包含投影、核验和必要的全图回退。日志中的理想评分上限仅扣除全量逐图矩阵向量乘法。

```bash
python graph_hierarchical_audit.py --repeats 7
python graph_hierarchical_audit.py --rank 96 --repeats 5
```

分项计时、参考名单验证和各边界的逐区域检查都由同一程序执行。原始记录见 `results/regional-tree-rank192.txt` 与 `results/regional-tree-rank96.txt`，讨论见 [分层谱残差核验实验](HIERARCHICAL_EXPERIMENT.md)。

## 固定缓存与同内存预算竞争力

继续使用两线程与相同地标数据目录。MNIST 竞争力对照在前面的两个图像档之外，需同目录下的 [训练标签](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz) 与 [测试标签](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz)，标签文件大小合计约 34 KB。它不依赖冻结特征权重。地标合库与 MNIST 每次各运行一个进程。含稠密惯性检查的运行，建议提前留出 3 GiB 可用内存。

```bash
python graph_cache_oracle_audit.py
python graph_competitiveness_audit.py --dataset roxford5k --sparse-build
python graph_competitiveness_audit.py --dataset rparis6k --sparse-build
python graph_competitiveness_audit.py --dataset pooled --sparse-build
python graph_competitiveness_audit.py --dataset mnist --mnist path/to/mnist --sparse-build
python graph_competitiveness_audit.py --dataset pooled --sparse-only
python graph_local_heat_audit.py --times 64
```

缓存上限诊断以已知真实残差构造对称区间。稀疏构建对照验证分解余量并检查同一前十目标。每种对照的计时范围与边界见 [竞争力实验](COMPETITIVENESS_EXPERIMENT.md) 及 `results/competitiveness-*.txt`。

## 余谱对角核验与自然图库

沿用地标描述符与本机 Qdrant 官方二进制配置。除 Qdrant 四客户端并发测试所用的单线程数学库设置以外，CPU 数学库可设为两线程。

```bash
python graph_residual_audit.py --dataset rparis6k --dataset roxford5k
python graph_residual_audit.py --dataset rparis6k --diagonal-only
python graph_qdrant_residual_audit.py --dataset rparis6k --dataset roxford5k
```

从 Big-ANN 官方数据文件下载指定字节范围。范围含 8 字节文件头，脚本按原始总行数、维度和实际读取行数验证数据。小库和大库均以同一前缀形成确定的图库。两条下载分别约 19.2 MB 和 19 KB。

```bash
curl -fL --range 0-19200007 --max-filesize 19200008 -o yfcc-gallery-prefix.u8bin https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/base.10M.u8bin
curl -fL --range 0-19207 --max-filesize 19208 -o yfcc-query-prefix.u8bin https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/query.public.100K.u8bin
python graph_natural_scale_audit.py --size 10000 --gallery yfcc-gallery-prefix.u8bin --queries yfcc-query-prefix.u8bin
python graph_natural_scale_audit.py --size 100000 --gallery yfcc-gallery-prefix.u8bin --queries yfcc-query-prefix.u8bin
```

十万规模对照执行全图热基线并测量部分对角工作块和有界无逆迭代。每项数据和假设见 [对角核验实验](RESIDUAL_DIAGONAL_EXPERIMENT.md) 及 `results/residual-*.txt`。

## 非负热核批量探测与证书校准

沿用两线程、上述地标描述符与 YFCC 前缀。巴黎和一万 YFCC 都构建 192 维缓存，并以校准与留出集合对测。十万档对所有节点产生分组热核对角上界，以逐点抽样检查上界及紧度。

```bash
python graph_diagonal_probe_audit.py --dataset rparis6k
python graph_diagonal_probe_audit.py --dataset rparis6k --pair-pilot
python graph_diagonal_probe_audit.py --dataset yfcc --size 10000 --gallery yfcc-gallery-prefix.u8bin --queries yfcc-query-prefix.u8bin
python graph_diagonal_probe_audit.py --dataset yfcc --size 100000 --gallery yfcc-gallery-prefix.u8bin --queries yfcc-query-prefix.u8bin
```

见 [证明和实验报告](DIAGONAL_PROBING_EXPERIMENT.md)。测试前可执行 `python -m unittest discover -s tests`，其中包含非正交 Ritz 基与正项探测的误差界检查。

## 余谱干扰与部分精算

沿用两线程和地标描述符。逐块传播仅累计组内余谱干扰，内存中不驻留完整热核。

```bash
python graph_partial_diagonal_audit.py --dataset rparis6k --dataset roxford5k
python graph_partial_diagonal_audit.py --dataset rparis6k --dataset roxford5k --coverage-only
```

见 [实验口径和结果](PARTIAL_DIAGONAL_EXPERIMENT.md)。

## 回退后的因果式对角精算

沿用相同资源设置。首个命令顺序访问地标组并重复同一批查询；第二个命令只用部分地标组预热，然后切换到此前未处理的地标组。每次更新真正运行局部矩阵函数传播，加入累计生命周期时间。

```bash
python graph_lazy_diagonal_audit.py --dataset rparis6k --dataset roxford5k
python graph_lazy_diagonal_audit.py --shift --dataset rparis6k --dataset roxford5k
```

见 [在线回放与精算摊销](CAUSAL_DIAGONAL_EXPERIMENT.md) 及 `results/lazy-diagonal-*.txt`。

不同照片之间的复用检验从同组和异组照片分别预热，查询阶段冻结其状态，并另行前向回放每张只访问一次的交替与随机序列。

```bash
python graph_view_transfer_audit.py --dataset rparis6k --dataset roxford5k
```

见 [不同照片的复用实验](VIEW_TRANSFER_EXPERIMENT.md) 和 `results/view-transfer-*.txt`。

## 论文排版

`paper/thesis.pdf` 已编译。编辑 `paper/main.tex` 与 `paper/chapters/`。如需重建图表，在安装 Matplotlib 后运行 `python paper/build_figures.py`。从 `paper/` 使用 `tectonic -X compile main.tex` 编译，或使用支持 `ctex` 和 Fandol 中文字体的 XeLaTeX 编译两次以上生成目录与前后引用。已编译 PDF 使用本机宋体和微软雅黑的嵌入子集，源码默认可用 Fandol，分页会随字体变化。
