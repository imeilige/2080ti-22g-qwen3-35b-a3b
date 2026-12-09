"""长提示词处理速度: python3 ptest.py [重复段数, 默认 80 约 3K token]"""
import json
import random
import sys
import time
import urllib.request

URL = "http://127.0.0.1:18084/v1/chat/completions"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
nonce = "[%d]" % random.randint(10 ** 8, 10 ** 9 - 1)
long = "请阅读以下材料并总结要点：" + nonce + "\n" + (
    "人工智能是研究如何让机器具有智能的一门学科，涵盖机器学习、深度学习、自然语言处理等方向。" * n)
body = json.dumps({
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": long + "\n\n请用一句话总结。"}],
    "reasoning_effort": "off",
    "max_tokens": 64,
    "temperature": 0,
}).encode()
req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as r:
    d = json.load(r)
ti = d.get("timings", {})
print("prompt_n=%d prompt_tok/s=%.1f gen_tok/s=%.1f total=%.1fs" % (
    ti.get("prompt_n", 0), ti.get("prompt_per_second", 0),
    ti.get("predicted_per_second", 0), time.time() - t0))
