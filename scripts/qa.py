"""常识/算术正确率: python3 qa.py [off|high]"""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:18084/v1/chat/completions"
TESTS = [
    ("计算: 17 * 23 = ?", ["391"], 400),
    ("一个长方形的长是12厘米,宽是8厘米,它的面积是多少平方厘米?", ["96"], 400),
    ("如果所有的猫都喜欢鱼,而咪咪是一只猫,那么咪咪喜欢鱼吗?只回答是或否。", ["是"], 400),
    ("1234 + 5678 = ?", ["6912"], 400),
    ("中国首都北京的人口大约是?请给出一个合理范围(万为单位)。", ["2000", "2100", "2200", "1800", "1900"], 600),
    ("请用一句话解释为什么天空是蓝色的。", ["散射", "瑞利", "波长"], 600),
    ("9的平方根是多少?只回答数字。", ["3"], 300),
    ("太阳系中最大的行星是?", ["木星"], 300),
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
        print(("PASS" if hit else "FAIL"), "|", q[:24], "=>", ans.strip().replace("\n", " ")[:60])
    except Exception as e:
        print("ERR", q[:20], e)
print("SCORE %d/%d  effort=%s  time=%.0fs" % (ok, tot, effort, time.time() - t0))
