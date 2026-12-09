# API 与网络接入

## 端点

| 端点 | 用途 |
|---|---|
| `127.0.0.1:18084` | llama-server 本机监听 |
| `10.126.126.127:11434` | EasyTier 虚拟网卡上的对外入口（TCP 代理） |
| `127.0.0.1:11434` | 本机也可以走 11434 |

协议是 **OpenAI Chat Completions**，不是 Ollama 原生协议。

可用路径：`/v1/models`、`/v1/chat/completions`、`/v1/completions`、`/health`、`/props`、`/metrics`。

不可用：`/api/tags`、`/api/chat`、`/api/generate`（均 404）。

## 为什么用代理而不是直接绑 11434

llama-server 的 `--host` 只能填一个地址：

- 绑 `127.0.0.1`：EasyTier 访问不到；
- 绑 `10.126.126.127`：本机 `127.0.0.1:18084` 的健康检查/预热脚本失效；
- 绑 `0.0.0.0`：物理网卡 `192.168.1.212` 也会监听，局域网能直接访问。

所以保留 `127.0.0.1:18084`，用 `proxy-11434.py` 在 `10.126.126.127:11434` 和 `127.0.0.1:11434` 上做纯 TCP 转发。只监听 EasyTier + 回环，局域网不可见（`ss -lnt` 可验证）。

## 启动代理

```bash
cd /opt/model/qwen4-35b-a3b
./start-proxy.sh          # 幂等，已在跑就跳过
pkill -f proxy-11434.py   # 停止
```

脚本内容见 [scripts/proxy-11434.py](../scripts/proxy-11434.py)。它是 asyncio 实现的双向管道，支持 SSE 流式，单进程可处理多并发。

开机自启（用户 crontab）：

```cron
@reboot sleep 25 && /opt/model/qwen4-35b-a3b/start-proxy.sh
```

## curl 示例

```bash
curl -s http://10.126.126.127:11434/v1/models

curl -s http://10.126.126.127:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用三句话介绍量子计算"}],
    "reasoning_effort": "off",
    "max_tokens": 256,
    "temperature": 0
  }'
```

流式：

```bash
curl -N http://10.126.126.127:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"写一首七言绝句"}],"reasoning_effort":"off","max_tokens":128,"stream":true}'
```

## Python（openai SDK）

```python
from openai import OpenAI

client = OpenAI(base_url="http://10.126.126.127:11434/v1", api_key="local")

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "解释一下 MoE 架构"}],
    max_tokens=512,
    temperature=0,
    extra_body={"reasoning_effort": "off"},
)
print(resp.choices[0].message.content)
```

## 思考模式

Qwen 默认开思考模式，响应里可能出现 `reasoning_content`。两个控制方式：

| 方式 | 写法 |
|---|---|
| 请求级 | `"reasoning_effort": "off"` / `"high"` |
| 模板参数 | `"chat_template_kwargs": {"enable_thinking": false}` |

注意：`"chat_template_kwargs": {"thinking": false}` **无效**（键名不对，实测仍会思考）。

小 `max_tokens` + 思考模式 = `content` 为空。这是接入时最常见的“模型不输出”问题。

## 接入 DeepSeek Harness（示例）

| 设置项 | 值 |
|---|---|
| Provider ID | `dlminer`（任意） |
| API 协议 | OpenAI Chat Completions |
| API 地址 | `http://10.126.126.127:11434/v1` |
| API Key | `local`（占位） |
| 模型 ID | `qwen4-35b-a3b` |
| 上下文窗口 | 131072 |
| 最大输出 | 1024–2048 |

如果 Harness 跑在 Mac 上，而两台机器不在同一个 EasyTier 网络，用 SSH 隧道：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18084:127.0.0.1:18084 <user>@<host>
```

然后把 Base URL 换成 `http://127.0.0.1:18084/v1`。

## 性能提示

- 单会话：`-np 1`，128K 上下文，112 tok/s；
- 多 Agent 并发：`./restart.sh NP=2`，双流聚合 145 tok/s，但每槽只有 64K；
- 流式首字实测 0.36 s（120 token 的短任务端到端 1.5 s，经 EasyTier）；
- 大量短请求场景建议开 prompt cache（llama-server 默认开启 slot 复用），重复前缀不用重算。

## 安全

- 服务只监听 EasyTier 虚拟网卡和回环，不监听 `192.168.1.212`；
- 无鉴权（llama-server 本身不支持 API key）。EasyTier 网络等同于内网，不要把这个端口再映射到公网；
- 如需公网访问，建议套一层带 token 的反向代理（Caddy/Nginx），不要直接暴露。
