# 单卡 22GB RTX 2080 Ti 跑 Qwen4-35B-A3B

> 说明：仓库名沿用了创建时的 `qwen3-35b-a3b`，实际部署的是 **Qwen4-35B-A3B**（ISTA-DASLab GSQ-RCO 量化）。

一台 2018 年的魔改 2080 Ti（22GB 显存），32GB 内存，i5-12400，单卡跑起 35B 总参 / 3B 激活的 MoE 模型。稳态生成 **112 tok/s**，长提示词处理 **~1400 tok/s**，128K 上下文只占 18.2GB 显存。

本文档记录完整部署过程、全部调参实验、踩过的坑和最终效果。

## 结果速览

| 指标 | 实测值 |
|---|---|
| 生成速度（稳态中位） | **112 tok/s**（106–119） |
| 提示词处理 | **1350–1400 tok/s**（2675 token / 1.9 s） |
| MTP 投机接受率 | ~58% |
| 正确率（常识/算术 8 题） | 8/8 |
| 正确率（多步推理 8 题） | 8/8（effort=off，11 s） |
| 显存占用（128K 上下文） | 18.2 GB / 22 GB |
| 上下文长度 | 默认 131072，32K 也实测通过 |
| 双并发聚合吞吐 | 145 tok/s（`-np 2`） |
| 硬件 | RTX 2080 Ti 22G 魔改 + i5-12400 + 32G RAM + NVMe |

对比参考文章（同款卡，111.9 tok/s），本部署在**提示词处理上快约 30%**，生成速度持平略优。

## 为什么这张卡能跑 35B

三个条件同时成立：

1. **MoE 架构**：总参数 35B，每个 token 只激活约 3B，计算量接近 3B 稠密模型。
2. **3.25bpw 量化**：ISTA-DASLab 的 GSQ-RCO `IQ3_XXS`，核心权重只有 14.5 GiB，能塞进 22GB 显存。
3. **ngram 查表外挂**：模型自带 20B 参数的 n-gram 嵌入查表（Q8_0 约 20.3 GiB），GGUF 把它拆成独立文件，用 `--ple` 挂载、`-ot per_layer_token_embd=CPU` 放 CPU 侧按需读取，不占显存。否则 14.5 + 20.3 = 35 GiB，单卡无解。

代价是：**21.7GB 的查表 + 15.5GB 的权重 > 32GB 内存**，page cache 会互相挤，这是本部署最大的性能坑（见下文）。

## 快速开始

以下命令在推理机上执行（路径按本机 `/opt/model/qwen4-35b-a3b`）。

```bash
# 1. 目录
sudo mkdir -p /opt/model/qwen4-35b-a3b && sudo chown $USER:$USER /opt/model/qwen4-35b-a3b
cd /opt/model/qwen4-35b-a3b

# 2. 下载权重（ISTA-DASLab 的 GSQ-RCO GGUF 仓库，取 IQ3_XXS 主权重 + Q8_0 ngram）
python3 -m venv .venv && source .venv/bin/activate
pip install -U huggingface_hub
hf download ISTA-DASLab/<GSQ-RCO-repo> \
  --include '*IQ3_XXS*.gguf' 'ngram/*Q8_0*' \
  --local-dir weights

# 3. 编译 llama.cpp（b13024，针对 sm_75 原生编译）
git clone --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp.git src/llama.cpp-b13024
cmake -S src/llama.cpp-b13024 -B src/llama.cpp-b13024/build-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DLLAMA_BUILD_SERVER=ON
cmake --build src/llama.cpp-b13024/build-sm75 --parallel 4 --target llama-server

# 4. 启动（脚本已含锁频、预热、MTP）
cp <repo>/scripts/run-qwen4.sh .
cp <repo>/scripts/restart.sh .
chmod +x run-qwen4.sh restart.sh
./run-qwen4.sh

# 5. 验证
curl -s http://127.0.0.1:18084/v1/models
```

需要 `sudo -n nvidia-smi`（免密）用于锁频；没有的话脚本会跳过锁频，速度会掉约一半。

## 默认配置

```bash
llama-server \
  --model weights/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple   weights/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  -ot per_layer_token_embd=CPU \
  --load-mode mmap --lazy-mode off \
  --host 127.0.0.1 --port 18084 --alias qwen4-35b-a3b \
  -ngl 99 -c 131072 -np 1 -b 256 -ub 256 \
  -t 6 -tb 12 -fa on --no-warmup \
  --spec-type draft-mtp --spec-draft-n-max 2
```

外加两件脚本做的事：

1. `nvidia-smi -lgc 1800,1800` 锁频（默认省电只有 1350MHz）。
2. 服务就绪后：丢掉主权重的页缓存 → `cat` 预热 21.7GB ngram → 再丢一次 → warmup。

## 关键优化（按收益排序）

| # | 优化 | 效果 |
|---|---|---|
| 1 | GPU 锁频 1800MHz | 1350MHz/122W → 1800MHz/237W，约 +70% |
| 2 | 开 MTP 投机解码 `draft-n-max 2` | 71.8 → 112 tok/s（+56%） |
| 3 | ngram 预热 + 页缓存顺序 | 中位 95 → 108–112，抖动大幅减小 |
| 4 | `-ub 256`（原 128） | 提示词处理 1081 → ~1400 tok/s（+29%） |
| 5 | `-t 6 -tb 12` | 优于 8/12 线程 |

## 文档索引

- [环境信息](docs/01-environment.md)
- [完整部署步骤](docs/02-deploy.md)
- [调参实验全记录](docs/03-tuning.md)
- [踩坑清单](docs/04-pitfalls.md)
- [性能与正确率数据](docs/05-benchmarks.md)
- [API / 网络接入](docs/06-api.md)
- [脚本目录](scripts/)

## 目录结构

```
.
├── README.md
├── docs/
│   ├── 01-environment.md
│   ├── 02-deploy.md
│   ├── 03-tuning.md
│   ├── 04-pitfalls.md
│   ├── 05-benchmarks.md
│   └── 06-api.md
└── scripts/
    ├── run-qwen4.sh        # 启动脚本（锁频/预热/参数）
    ├── restart.sh          # 安全重启（环境变量覆盖参数）
    ├── start-proxy.sh      # 11434 代理启动（幂等）
    ├── proxy-11434.py      # EasyTier 地址上的 OpenAI 兼容入口
    ├── bench5.py           # 5 提示词快速基准
    ├── bench10.py          # 带 3 轮热身的稳定基准
    ├── par.py              # 并发吞吐测试
    ├── qa.py               # 常识/算术正确率
    ├── hard.py             # 多步推理正确率
    └── ptest.py            # 长提示词处理速度
```

## 参考

- 硬件思路与起点：[魔改 2080 Ti 续命，单卡跑起 Qwen4-35B-A3B](https://www.52nlp.cn/ainlp-ea385bc337baa2d0ed6d)
- 推理引擎：[llama.cpp b13024](https://github.com/ggml-org/llama.cpp)
- 量化权重：ISTA-DASLab GSQ-RCO（Hugging Face）
- 模型：[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## 实测环境

Linux Mint 22.3 / kernel 7.0.0-44 / i5-12400 / 31GiB RAM + 61GiB swap / NVMe / RTX 2080 Ti 22528MiB (CC 7.5, PCIe 3.0 x16) / 驱动 595.112.07 / CUDA 12.0。

所有数据均为本机实测，非估算。
