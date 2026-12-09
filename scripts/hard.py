"""多步推理/陷阱题正确率: python3 hard.py [off|high]"""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:18084/v1/chat/completions"
TESTS = [
    ("小明有15个苹果,吃了3个,又买了8个,然后平均分给4个朋友,每人几个?", ["5"], 800),
    ("一个数加上它的一半等于30,这个数是多少?", ["20"], 800),
    ("如果今天是星期三,那么100天后是星期几?", ["五", "5"], 800),
    ("3个人3天喝3桶水,9个人9天喝几桶水?", ["27"], 800),
    ("一个笼子里有鸡和兔共35个头,94只脚,鸡和兔各几只?", ["23", "12"], 1000),
    ("找出规律: 2, 6, 12, 20, 30, 下一个是?", ["42"], 800),
    ("1000减去它的10%再减去剩下的10%,结果是多少?", ["810"], 900),
    ("5台机器5分钟生产5个零件,100台机器生产100个零件需要几分钟?", ["5"], 800),
]
effort = sys.argv[1] if len(sys.argv) > 1 else "off"
ok = 0
tot = 0
t0 = time.time()
for q, keys, mt in TESTS:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": q}],
        "reasoning_effort": effort,
        "max_tokens": mt,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
        ans = d["choices"][0]["message"]["content"] or ""
        hit = any(k in ans for k in keys)
        tot += 1
        ok += int(hit)
        print(("PASS" if hit else "FAIL"), "|", q[:22], "->", ans.strip().replace("\n", " ")[-50:])
    except Exception as e:
        print("ERR", q[:20], e)
print("HARD_SCORE %d/%d effort=%s time=%.0fs" % (ok, tot, effort, time.time() - t0))
