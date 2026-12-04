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

## 论文排版

`paper/thesis.pdf` 已编译。编辑 `paper/main.tex` 与 `paper/chapters/`。如需重建图表，在安装 Matplotlib 后运行 `python paper/build_figures.py`。从 `paper/` 使用 `tectonic -X compile main.tex` 编译，或使用支持 `ctex` 和 Fandol 中文字体的 XeLaTeX 编译两次以上生成目录与前后引用。已编译 PDF 使用本机宋体和微软雅黑的嵌入子集，源码默认可用 Fandol，分页会随字体变化。
