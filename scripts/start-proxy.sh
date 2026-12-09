#!/bin/bash
# 启动 11434 代理 (幂等)
cd /opt/model/qwen4-35b-a3b || exit 1
if ss -lnt 2>/dev/null | grep -q "10.126.126.127:11434"; then exit 0; fi
setsid nohup python3 ./proxy-11434.py >> /tmp/qwen4-proxy.log 2>&1 < /dev/null &
