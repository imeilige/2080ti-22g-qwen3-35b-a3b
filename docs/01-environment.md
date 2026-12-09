# 环境信息

推理机为二手/魔改台式机，无显示器（HDMI 诱骗头），通过 EasyTier 虚拟内网 + SSH 远程操作。

## 硬件

| 项目 | 规格 |
|---|---|
| CPU | Intel Core i5-12400（6 核 12 线程，最高 4.4 GHz，18 MB L3） |
| 内存 | 31 GiB DDR4 + 61 GiB swap |
| 硬盘 | NVMe `/dev/nvme1n1p1`，755 GB（已用 283 GB） |
| GPU | NVIDIA GeForce RTX 2080 Ti **魔改 22 GB**（22528 MiB），CC 7.5 |
| GPU 功耗 | 默认上限 250 W（硬件最大 280 W） |
| GPU 频率 | 默认 boost 2100 MHz；省电态 1350 MHz |
| PCIe | 3.0 x16（负载时 Gen3；空闲时显示 Gen2，属省电降速，见下文） |
| 网络 | 千兆有线；EasyTier 虚拟网卡 `tun0 = 10.126.126.127/24` |

### 关于“PCIe 2.0 x16”的误会

空闲时 `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current` 会返回 `2, 16`，看起来像跑在 PCIe 2.0。实际不是：

```bash
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
# 2, 3, 16, 16   ← max 是 3，current 只是空闲值
```

GPU 空闲时会主动把 PCIe 链路降到 Gen1/Gen2 省电（NVIDIA 的 link power management）。实测生成 1200 token 期间每 0.2 s 采样 69 次，**负载期间全部是 Gen3**，只在结束后的空闲采样里回落到 Gen2。

判断真有问题的标准：

- `pcie.link.gen.max` < 3 → 插槽/BIOS/转接线限制；
- `pcie.link.width.max` < 16 → 接触不良、转接线或插槽问题；
- 负载中也上不到 max → 异常。

对本工作负载影响本来就很小：权重常驻显存，生成阶段几乎没有 PCIe 流量。实测冷启动 40–60 s、2675 token 提示词 1.9 s，均正常。

## 系统 / 驱动 / 工具链

| 项目 | 版本 |
|---|---|
| 发行版 | Linux Mint 22.3 |
| 内核 | 7.0.0-44-generic |
| NVIDIA 驱动 | 595.112.07 |
| CUDA Toolkit（nvcc） | 12.0.140 |
| 驱动支持上限 | CUDA 13.2 |
| 编译器 | GCC 13.3.0 |
| 构建工具 | CMake + Ninja |

> 编译 llama.cpp 用的是 `-DCMAKE_CUDA_ARCHITECTURES=75-real`，只生成 sm_75 的 SASS，避免运行时 JIT 回退 PTX 带来的额外开销（实测约 +3 tok/s）。

## 模型文件

目录：`/opt/model/qwen4-35b-a3b/weights/`

| 文件 | 大小 | 作用 |
|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 14.5 GiB（14819 MiB） | 主权重（3.25 bpw） |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | 20.3 GiB（20753 MiB） | per-layer token embedding / n-gram 查表 |

模型卡推荐 BF16 版查表（约 40.96 GB），本机为省磁盘和下载时间选了 Q8_0。

## 软件栈

| 组件 | 版本 / 说明 |
|---|---|
| llama.cpp | b13024（commit 2ed8d097），自编译 sm_75 CUDA 后端 |
| 构建目录 | `src/llama.cpp-b13024/build-sm75`（486 MB） |
| 服务端口 | `127.0.0.1:18084`，OpenAI 兼容 `/v1` |
| 对外入口 | `10.126.126.127:11434`（TCP 代理，见 [06-api](06-api.md)） |

## 运行态资源占用（128K 上下文，`-np 1`）

| 资源 | 占用 |
|---|---|
| 显存 | 18.2 GB / 22 GB（余约 4 GB） |
| 内存 | 进程常驻低；page cache 约 20 GB（ngram），free 约 8 GB |
| GPU 频率 | 锁 1800 MHz（锁 2100 会撞 250 W 功耗墙回落到 ~1875） |
| GPU 功率 | 生成时 220–245 W |
| 温度 | 40–64 ℃（风冷，未改装散热） |
| swap | 占用约 3.6 GB（内存压力下的正常现象） |

## 为什么显存只用 18.2G 不塞满 22G

显存里只放**计算权重 + KV cache + 运行时缓冲**。21.7 GB 的 ngram 查表故意留在 CPU/SSD：

- 14.5 GB 权重 + 20.3 GB 查表 = 34.8 GB，物理上塞不进 22 GB；
- 查表是每个 token 的 gather，放 CPU 只增加极少延迟，放显存则需要 GPU 显存带宽做随机读，不划算；
- 留 4 GB 余量给长上下文和并发。实测 256K 上下文（f16 KV）会到 21.7 GB，余 0.8 GB，容易 OOM，所以 128K 是甜点。

## 混合注意力带来的额外红利

模型 40 层中 30 层是线性 DeltaNet（状态大小恒定，不随上下文增长），只有 10 层是带 KV 的稀疏注意力，所以：

- 32K → 128K，显存只从约 15.3 GB 涨到 18.2 GB；
- 生成速度几乎不随上下文长度下降。

这一点和普通 Transformer 差别很大，值得在选上下文长度时利用。
