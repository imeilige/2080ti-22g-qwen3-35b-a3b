#!/bin/bash
# restart.sh [ENV=VAL ...]  — 安全重启 llama-server
# 用 pkill -x 精确匹配进程名; pkill -f 会连 SSH 会话一起杀掉
cd /opt/model/qwen4-35b-a3b || exit 1
pkill -x llama-server 2>/dev/null
sleep 3
env "$@" setsid ./run-qwen4.sh > /tmp/qwen4.out 2> /tmp/qwen4.err < /dev/null &
echo "launched pid $!"
