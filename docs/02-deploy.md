# 完整部署步骤

按顺序执行，每步都有验收命令。

## 0. 前置检查

```bash
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv
free -h
df -h /opt
nvcc --version
```

验收标准：

- 显存识别为 **22528 MiB**（魔改 22G 卡）；
- `compute_cap = 7.5`；
- `nvcc` 可用（没有的话装 CUDA Toolkit；`nvidia-smi` 右上角的 CUDA 版本只是驱动支持上限，不代表装了编译器）；
- `/opt` 所在盘剩余 ≥ 60 GB（两个模型文件约 35 GB + 构建产物）。

## 1. 准备工作目录

```bash
sudo mkdir -p /opt/model/qwen4-35b-a3b
sudo chown $USER:$USER /opt/model/qwen4-35b-a3b
cd /opt/model/qwen4-35b-a3b
```

## 2. 下载模型

从 ISTA-DASLab 的 GSQ-RCO GGUF 仓库下载两份文件（主权重 + ngram 查表）。国内网络建议用 `hf-mirror` 或 ModelScope 镜像，支持断点续传。

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -U huggingface_hub

export HF_ENDPOINT=https://hf-mirror.com
hf download ISTA-DASLab/<GSQ-RCO-repo> \
  --include '*IQ3_XXS*.gguf' 'ngram/*Q8_0*' \
  --local-dir weights
```

下载后目录应类似：

```
weights/
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   # 14.5 GiB
└── ngram/
    └── Qwen4-35B-A3B-ngram-Q8_0.gguf                    # 20.3 GiB
```

> 模型卡里的 BF16 版查表约 41 GB，除非有特殊精度需求，Q8_0 足够且省一半磁盘。

验收：

```bash
du -h weights/*.gguf weights/ngram/*.gguf
```

## 3. 编译 llama.cpp（sm_75 原生）

```bash
sudo apt install -y build-essential git cmake ninja-build libcurl4-openssl-dev

git clone --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp.git src/llama.cpp-b13024

cmake -S src/llama.cpp-b13024 -B src/llama.cpp-b13024/build-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DLLAMA_BUILD_SERVER=ON

cmake --build src/llama.cpp-b13024/build-sm75 --parallel 4 --target llama-server
```

如果 CMake 找不到 `nvcc`，加 `-DCMAKE_CUDA_COMPILER=$(which nvcc)` 或把 CUDA 的 `bin` 加进 `PATH`。

验收：

```bash
./src/llama.cpp-b13024/build-sm75/bin/llama-server --list-devices
```

应能看到 RTX 2080 Ti（22528 MiB）。

## 4. 第一次启动：先小上下文跑通

不要一上来就 128K。先用 4K 上下文确认整条链路（权重加载、ngram 挂载、CUDA 后端）没问题：

```bash
./src/llama.cpp-b13024/build-sm75/bin/llama-server \
  --model weights/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple   weights/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  -ot per_layer_token_embd=CPU \
  --load-mode mmap --lazy-mode off \
  --host 127.0.0.1 --port 18084 --alias qwen4-35b-a3b \
  -ngl 99 -c 4096 -np 1 -b 256 -ub 128 -t 6 -tb 12 -fa on --no-warmup
```

另开一个终端：

```bash
curl -s http://127.0.0.1:18084/health
curl -s http://127.0.0.1:18084/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"江苏省会是哪里？只回答城市名。"}],"reasoning_effort":"off","max_tokens":32}'
```

应返回“南京”。

> 第一次启动会从磁盘读 35 GB 文件，机械盘要几分钟，NVMe 约 40–60 s。健康检查返回 ok 时模型通常已加载完，但 ngram 还没进 page cache，此时请求会偏慢，属正常。

## 5. 打开 MTP（最大的单项提速）

```bash
... --spec-type draft-mtp --spec-draft-n-max 2
```

4K 上下文下：关闭 MTP 约 72 tok/s，开启后 108–112 tok/s。

## 6. 扩到 128K 上下文

把 `-c 4096` 改成 `-c 131072`。显存从 15.3 GB 涨到 18.2 GB，仍有余量。

**不要**直接上 256K：f16 KV 下会到 21.7 GB，只剩 0.8 GB，实测容易 OOM。若确实需要 256K，用 `-ctk q8_0 -ctv q8_0` 换显存，但速度会掉约 20%。

## 7. 使用优化后的启动脚本

把仓库里的脚本放到工作目录：

```bash
cp scripts/run-qwen4.sh scripts/restart.sh .
chmod +x run-qwen4.sh restart.sh
```

`run-qwen4.sh` 会做三件事：

1. **锁频**：`nvidia-smi -pm 1` + `nvidia-smi -lgc 1800,1800`（需要 `sudo -n` 免密）；
2. **预热**：等服务就绪后，先对主权重做 `posix_fadvise(DONTNEED)` 释放 15 GB 页缓存，再 `cat` 20 GB ngram，再释放一次，最后发一条短请求 warmup；
3. **启动**：带默认最优参数（128K / ub 256 / draft-mtp 2）。

常用命令：

```bash
./restart.sh                    # 用默认参数重启
./restart.sh NP=2               # 双并发（每槽 64K）
./restart.sh CTX=32768          # 临时改上下文
./restart.sh SPECTYPE=none      # 关闭 MTP（对比用）
./restart.sh KVTYPE=q8_0 CTX=262144   # 256K + q8 KV
```

验收：

```bash
pgrep -a llama-server | head -1
nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw,temperature.gpu --format=csv,noheader
free -g | sed -n 2p
```

期望：显存约 18.2 GB、频率 1800 MHz、free 约 8 GB + cache 约 20 GB。

## 8. 对外提供 11434（可选）

见 [06-api.md](06-api.md)。核心是 `proxy-11434.py` + `start-proxy.sh`，把 `127.0.0.1:18084` 转发到 `10.126.126.127:11434`，只监听 EasyTier 网卡和回环。

## 9. 开机自启（可选）

这台机器没有显示器，靠 EasyTier 远程，重启后自动拉起比较省事。用用户级 crontab（不需要 root）：

```bash
crontab -e
```

加入：

```cron
@reboot sleep 20 && /opt/model/qwen4-35b-a3b/run-qwen4.sh >> /tmp/qwen4.boot.log 2>&1
@reboot sleep 25 && /opt/model/qwen4-35b-a3b/start-proxy.sh
```

如果更喜欢 systemd，且 `sudo` 可用，可以写一个 `qwen4-llama.service`（`Restart=always`、`KillSignal=SIGINT`、`TimeoutStartSec=600`）。本机 `sudo` 需要密码，所以最终用了 crontab。

## 10. 日常运维

```bash
tail -f /tmp/qwen4.err          # 服务日志
tail -f /tmp/qwen4-prewarm.log  # 预热日志
tail -f /tmp/qwen4-proxy.log    # 11434 代理日志
./restart.sh                    # 掉速/异常时重启
```

掉速最常见的原因是 page cache 被别的 IO 挤掉，重启一次（脚本会重新预热）即可恢复。
