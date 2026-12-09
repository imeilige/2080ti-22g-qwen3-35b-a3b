# 踩坑清单

按“症状 → 原因 → 解决”整理，都是本机实际遇到的。

## 1. 速度只有 50–67 tok/s，GPU 功率只有 122 W

**症状**：`nvidia-smi` 显示频率 1350 MHz、功率 122 W，跑分远低于文章里的 111.9。

**原因**：2080 Ti 默认省电策略，推理负载下不 boost。

**解决**：

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1800,1800
```

恢复默认：`sudo nvidia-smi -rgc`。

**反例**：曾经把下限设成 1350（`-lgc 1350,1350`），等于把卡锁死在低频，反而更慢。

## 2. 锁 2000/2100 却只跑出 1875–1905 MHz

**症状**：设定更高频率，实际频率上不去，功耗钉在 250 W。

**原因**：撞到 250 W 功耗墙（`power.limit` 默认 250 W，硬件上限 280 W）。

**解决**：不要追高频。1800 MHz 已能跑到 220–245 W 区间，性价比最高；只多 2–4 tok/s，温度噪声都更差。

## 3. 第一批请求极慢（18 秒才出字，磁盘狂读）

**症状**：服务刚起来时，生成速度 27–78 tok/s 剧烈抖动，`iotop` 看到每秒读几百 MB。

**原因**：ngram 查表 20.3 GB 是随机访问，冷缓存时每次查表都打到 NVMe。

**解决**：服务就绪后预热：

```bash
cat weights/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf > /dev/null
```

脚本已内置，并会用 `vmtouch -qt`（如果装了）代替 `cat`。

## 4. 预热了还是只有 90 多 tok/s —— 页缓存顺序错了

**症状**：先 `cat` ngram、再启动服务，稳态只有 94–96 tok/s，`free` 显示 free 只有 2 GB。

**原因**：15.5 GB 主权重 + 21.7 GB 查表 = 37 GB > 31 GB 内存。谁后读谁把对方挤掉。服务加载权重时会挤掉刚预热的查表。

**解决**：**先释放、再预热**：

1. 等服务加载完（`/health` 返回 ok）；
2. 对主权重 `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`，丢掉它的页缓存；
3. `cat` ngram；
4. 再丢一次主权重缓存；
5. 发一条短请求 warmup。

效果：free 从 2 GB 变成 8 GB，cache 从 16 GB 变成 20 GB，中位 95 → 108–112，抖动明显减小。

> 主权重已经在显存里，CPU 侧不需要再读，所以丢它的页缓存是安全的。实测丢掉后连续 11 轮基准无异常。

## 5. `-ub 128` 让长提示词处理慢 30%

**症状**：生成速度正常，但 Agent 场景首字很慢（1 万 token 要 9 秒以上）。

**原因**：`-ub 128` 的批处理吞吐不足。

**解决**：`-ub 256`，提示词处理从 1081 提到 1350–1400 tok/s，生成不受影响。

## 6. 不加 MTP 只有 72 tok/s

**原因**：模型带 MTP 头，不开等于白扔掉 56% 的性能。

**解决**：`--spec-type draft-mtp --spec-draft-n-max 2`。

## 7. 以为 ngram 也能做投机解码

**症状**：`--spec-type draft-mtp,ngram-mod` 只有 92 tok/s，`ngram-cache` 只有 61。

**原因**：ngram 查表命中要额外随机内存访问，收益抵不过开销。

**解决**：只用 `draft-mtp`。

## 8. KV 量化省了显存却掉 20% 速度

**症状**：`-ctk q8_0 -ctv q8_0` 后显存从 18.2 GB 降到 16.9 GB，但生成从 112 掉到 87。

**原因**：q8 KV 在注意力计算时要反量化，Turing 的 Tensor Core 对 f16 更友好。

**解决**：只有必须上 256K 时才用 q8；128K 用默认 f16。

## 9. 256K 上下文把显存吃满

**症状**：`-c 262144` 显存到 21.7 GB，只剩 0.8 GB，稍有并发就 OOM。

**解决**：默认 128K（18.2 GB）。32K→128K 速度几乎不变（混合注意力，30 层线性状态不随上下文增长），没必要为了数字冒险。

## 10. `--load-mode none` 把内存吃光

**症状**：RSS 22.8 GB，可用内存只剩 7.8 GB，系统开始 swap。

**原因**：权重全部读进匿名内存，和 ngram 抢 RAM。

**解决**：保持 `mmap`。`dio` 虽然不污染页缓存，但提示词处理从 1400 掉到 1050，也不采用。

## 11. 返回内容为空，只有 `reasoning_content`

**症状**：`max_tokens` 设得小（如 120）时，`content` 为空，`finish_reason=length`。

**原因**：Qwen 默认开思考模式，思考 token 把预算吃光了。

**解决**：请求里加 `"reasoning_effort": "off"`，或 `"chat_template_kwargs": {"enable_thinking": false}`。难题需要思考时再设 `"high"`。

实测 off 与 high 在 16 道题上正确率相同，但 high 慢 4 倍，所以默认建议 off。

## 12. 把 11434 当成 Ollama 原生接口

**症状**：客户端请求 `/api/tags`、`/api/chat` 返回 404。

**原因**：llama-server 只实现 OpenAI 兼容接口。`/v1/models` 返回的 JSON 字段看着像 Ollama，但 `/api/*` 不存在。

**解决**：客户端选“OpenAI 兼容 / OpenAI API”，Base URL 用 `http://<host>:11434/v1`。若必须用 Ollama 原生协议，需要在代理里做一层转换（本仓库未实现）。

## 13. `pkill -f llama-server` 把自己 SSH 会话杀了

**症状**：执行重启命令后连接直接断开。

**原因**：`pkill -f` 匹配整条命令行，SSH 会话里执行的脚本文本也含 `llama-server` 字样，被一起杀掉。

**解决**：用 `pkill -x llama-server`（精确匹配进程名），脚本已这样写。

## 14. `/health` 返回 ok 不等于可以跑基准

**症状**：健康检查 ok 后立刻测速，第一轮只有 50–70。

**原因**：模型加载完 ≠ ngram 预热完。预热是脚本后台做的，需要几十秒。

**解决**：等 `/tmp/qwen4-prewarm.log` 出现 `prewarm+warmup done`，或先发两条短请求热身。

## 15. 显存 22G 却只用 18G，以为浪费

**原因**：ngram 查表 20.3 GB 物理上塞不进显存（14.5 + 20.3 > 22），故意留在 CPU/SSD。18.2 GB 是“权重 + KV + 缓冲”，剩 4 GB 是安全余量。

**结论**：不是没吃满，是设计如此。

## 16. 32 GB 内存是真正的瓶颈，不是显存

**症状**：swap 占用 3.6 GB，偶发掉速。

**原因**：15.5 GB 权重文件 + 21.7 GB 查表 > 31 GB 内存，内核在两者之间做 LRU。

**解决**：按第 4 条的顺序预热；如果经常被其他程序挤掉缓存，重启服务即可恢复。彻底解决需要 64 GB 内存。

可选（需要 root）：`vm.swappiness=10`、`vm.vfs_cache_pressure=50`，但不建议在没测过的情况下乱调。

## 17. 显卡显示跑在 PCIe 2.0 x16（虚惊一场）

**现象**：`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current` 返回 `2, 16`。

**原因**：这是 GPU 空闲时的省电降速，不是故障。`pcie.link.gen.max` 仍是 3。负载中采样 69 次全部是 Gen3，任务结束后才回落到 Gen2。

**判断方法**：看 `max` 而不是 `current`；只有 `gen.max < 3` 或 `width.max < 16` 才是插槽/转接线/BIOS 问题。

**影响**：无。权重常驻显存，生成阶段几乎没有 PCIe 流量。

## 18. systemd 自启装不上：sudo 需要密码

**症状**：`sudo cp ... /etc/systemd/system/` 提示需要密码；但 `sudo -n nvidia-smi` 可以。

**原因**：`/etc/sudoers.d` 只对 `nvidia-smi` 等少数命令免密。

**解决**：用用户级 crontab `@reboot`（本仓库采用），或者拿到密码后再装 systemd 服务。
