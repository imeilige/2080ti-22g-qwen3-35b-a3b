"""并发吞吐测试: python3 par.py [并发数] [max_tokens]"""
import json
import sys
import threading
import time
import urllib.request

URL = "http://127.0.0.1:18084/v1/chat/completions"
PROMPTS = [
    "用500字介绍量子计算的基本原理，包括量子比特、叠加、纠缠和退相干。",
    "用500字解释TCP拥塞控制的慢启动、拥塞避免、快重传和快恢复。",
    "用500字说明为什么GPU适合深度学习训练，涉及SIMT、显存带宽、TensorCore。",
]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 300
res = []
lock = threading.Lock()


def one(i):
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": TOK,
        "temperature": 0,
    }).encode()
    t0 = time.time()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    dt = time.time() - t0
    ct = d["usage"]["completion_tokens"]
    pt = d["usage"]["prompt_tokens"]
    with lock:
        res.append((i, pt, ct, dt, ct / dt))


ths = [threading.Thread(target=one, args=(i,)) for i in range(N)]
t0 = time.time()
for t in ths:
    t.start()
for t in ths:
    t.join()
wall = time.time() - t0
for i, pt, ct, dt, s in sorted(res):
    print(f"stream{i}: prompt={pt} out={ct} {dt:.1f}s {s:.1f} tok/s")
tot = sum(r[2] for r in res)
print(f"WALL {wall:.1f}s total_out={tot} AGG={tot/wall:.1f} tok/s  per_stream_avg={sum(r[4] for r in res)/len(res):.1f}")
