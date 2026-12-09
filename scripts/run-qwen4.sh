#!/bin/bash
# Qwen4-35B-A3B 启动脚本 (综合优化版 v0.3, 2026-12-09)
# 放置位置: /opt/model/qwen4-35b-a3b/run-qwen4.sh
cd /opt/model/qwen4-35b-a3b
W=./weights
MODEL="$W/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
NGRAM="$W/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
BIN=./src/llama.cpp-b13024/build-sm75/bin/llama-server

# 1) 锁频: 2080Ti 默认只有 1350MHz/122W, 不锁会少一半性能
if [ "${LOCKCLK:-1}" = "1" ]; then
  if [ "$(id -u)" = "0" ]; then NG=""; else NG="sudo -n"; fi
  $NG nvidia-smi -pm 1 >/dev/null 2>&1
  $NG nvidia-smi -lgc ${CLK:-1800},${CLK:-1800} >/dev/null 2>&1 && echo "[run-qwen4] GPU clock locked ${CLK:-1800}MHz"
fi

drop_model_cache() {
  python3 - "$MODEL" <<'EOF' >/dev/null 2>&1
import os,sys
fd=os.open(sys.argv[1],os.O_RDONLY)
os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
os.close(fd)
EOF
}

# 2) 预热: 顺序不能反 —— 先丢主权重的页缓存, 再灌 ngram, 再丢一次
if [ "${AUTOWARM:-1}" = "1" ]; then
  (
    for i in $(seq 1 240); do
      h=$(curl -s --max-time 2 http://127.0.0.1:18084/health 2>/dev/null)
      if echo "$h" | grep -q '"ok"'; then
        sleep 2
        drop_model_cache
        if command -v vmtouch >/dev/null 2>&1; then vmtouch -qt "$NGRAM" >/dev/null 2>&1; else cat "$NGRAM" > /dev/null; fi
        drop_model_cache
        curl -s --max-time 60 http://127.0.0.1:18084/v1/chat/completions \
          -H "Content-Type: application/json" \
          -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好，介绍一下你自己。"}],"max_tokens":32,"temperature":0}' >/dev/null 2>&1
        echo "[run-qwen4] prewarm+warmup done $(date +%T)" >> /tmp/qwen4-prewarm.log
        break
      fi
      sleep 1
    done
  ) &
fi

KVARGS=()
if [ -n "${KVTYPE:-}" ]; then KVARGS=(-ctk "$KVTYPE" -ctv "$KVTYPE"); fi
SPECARGS=()
ST="${SPECTYPE:-draft-mtp}"
if [ "$ST" != "none" ]; then SPECARGS=(--spec-type "$ST" --spec-draft-n-max ${DRAFTN:-2}); fi

exec "$BIN" \
  --model "$MODEL" \
  --ple "$NGRAM" \
  -ot per_layer_token_embd=CPU \
  --load-mode ${LOADMODE:-mmap} --lazy-mode ${LAZYMODE:-off} \
  --host 127.0.0.1 --port 18084 --alias qwen4-35b-a3b \
  -ngl 99 -c ${CTX:-131072} -np ${NP:-1} -b ${BATCH:-256} -ub ${UBATCH:-256} -t ${THREADS:-6} -tb ${TBATCH:-12} \
  -fa on --no-warmup \
  "${SPECARGS[@]}" "${KVARGS[@]}" "$@"
