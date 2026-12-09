"""稳定基准: 先跑 3 条热身不计入, 再测 6 条取中位数."""
import json
import statistics
import subprocess
import threading
import time
import urllib.request

URL = "http://127.0.0.1:18084/v1/chat/completions"
PROMPTS = [
    "请写一篇关于人工智能发展历程的长文，至少千字。",
    "详细讲讲多层神经网络的原理与应用。",
    "介绍一下量子计算的基本概念和前景。",
    "解释一下什么是区块链，以及它的典型应用场景。",
    "简述中国四大发明及其历史影响。",
    "说明一下为什么海水是咸的，从地质和化学角度解释。",
    "写一段关于秋天的散文，要求有画面感。",
    "解释光合作用的过程，并说明其意义。",
]


def one(p):
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": p}],
        "reasoning_effort": "off",
        "max_tokens": 200,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


for i in range(3):
    one(PROMPTS[i])
    print("warm", i, flush=True)

speeds = []
accs = []
samples = []
stop = [False]


def sampler():
    while not stop[0]:
        try:
            samples.append(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.sm", "--format=csv,noheader"],
                text=True).strip())
        except Exception:
            pass
        time.sleep(0.3)


t = threading.Thread(target=sampler)
t.start()
for p in PROMPTS[3:]:
    d = one(p)
    ti = d.get("timings", {})
    sp = ti.get("predicted_per_second", 0)
    speeds.append(sp)
    dn = ti.get("draft_n", 0)
    da = ti.get("draft_n_accepted", 0)
    if dn:
        accs.append(da / dn)
    print("run: %.1f tok/s acc=%d/%d" % (sp, da, dn), flush=True)
stop[0] = True
t.join()
sm = []
pw = []
for s in samples:
    try:
        sm.append(int(s.split(",")[2].split()[0]))
    except Exception:
        pass
    try:
        pw.append(float(s.split(",")[1].split()[0]))
    except Exception:
        pass
print("WARM-MEDIAN=%.1f MEAN=%.1f (min %.1f max %.1f) MTPacc=%.1f%% SMmax=%d PWmax=%.0f" % (
    statistics.median(speeds), statistics.mean(speeds), min(speeds), max(speeds),
    100 * statistics.mean(accs) if accs else 0, max(sm) if sm else 0, max(pw) if pw else 0))
