#!/bin/bash
# RSI autoloop: 定时循环的落地脚本（由外部 cron/agent 唤起）。
# 职责: ①GPU 占用守卫（遇占跳过本轮, 只记录）②8196 不在则拉起 ③record.sh 采集
#        ④render.py 刷新数据 ⑤看板 HTTP 保活 ⑥状态写 /tmp/rsi/loop-state.json（供看板消费）
# 退出码: 0=正常完成一轮; 10=GPU 被占跳过; 20=拉起服务失败
set -u
PROFILE="/work/Strata/terminal/strata-x41-preview-iq4xs-q6k.json"
SCRIPTS=/work/Strata/tools/rsi
STATE=/tmp/rsi/loop-state.json
TAG="${1:-auto}"

json_state() {  # $1=status $2=note
  python3 - "$1" "$2" "$TAG" <<'PY'
import json, sys, time
s = {"status": sys.argv[1], "note": sys.argv[2], "tag": sys.argv[3],
     "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
try:
    prev = json.load(open("/tmp/rsi/loop-state.json"))
    hist = prev.get("history", [])
    hist.append({"ts": s["ts"], "status": s["status"], "note": s["note"][:120]})
    s["history"] = hist[-40:]
except Exception:
    s["history"] = []
json.dump(s, open("/tmp/rsi/loop-state.json", "w"), ensure_ascii=False, indent=1)
PY
}

# ① 看板 HTTP 保活（独立 8310, 不占 GPU）
curl -sS -m 2 http://127.0.0.1:8310/index.html >/dev/null 2>&1 || {
  cd /tmp/rsi/public && setsid python3 -m http.server 8310 --bind 0.0.0.0 >/tmp/rsi-dashboard-http.log 2>&1 &
}

# ② GPU 占用守卫（策略 1A）: 自有 = 容器内存在 dsv41 引擎进程（8196/8097 都算自家人不互杀）
#    注意 nvidia-smi 的 pid 是宿主机 namespace 视角（容器内 [Not Found]），进程名匹配不可靠 → 改判容器内进程
if pgrep -f "strata-dsv41.*--serve" >/dev/null 2>&1; then
  # 有 dsv41 在跑：若 8196 健康则继续采集；否则是别端口的自家实验（如 8097 sanitizer）→ 尊重互斥跳过
  H0=$(curl -sS -m 2 http://127.0.0.1:8196/health 2>/dev/null || true)
  case "$H0" in
    *'"loaded": true'*) echo "[autoloop] 8196 ready（自有引擎在跑）";;
    *)
      OTHER=$(pgrep -af "strata-dsv41.*--serve" | head -2 | tr '\n' ' ')
      NOTE="另有自家 dsv41 实验占卡（非 8196），跳过本轮: ${OTHER:0:140}"
      echo "[autoloop] $NOTE"
      json_state "skip-gpu-busy" "$NOTE"
      exit 10;;
  esac
else
  # 容器内无 dsv41：还有别的进程占 GPU 吗？
  APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
  if [ "${APPS:-0}" -gt 0 ]; then
    NOTE="GPU 被 ${APPS} 个外来进程占用（宿主机 ns pid: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr '\n' ' ')）"
    echo "[autoloop] $NOTE"
    json_state "skip-gpu-busy" "$NOTE"
    exit 10
  fi
fi

# ③ 8196 健康？不在则拉起（profile 由 strata serve 管理）
H=$(curl -sS -m 2 http://127.0.0.1:8196/health 2>/dev/null || true)
case "$H" in
  *'"loaded": true'*) echo "[autoloop] 8196 ready";;
  *)
    echo "[autoloop] 8196 未就绪(响应: ${H:0:60})，拉起 profile 服务…"
    json_state "starting-service" "拉起 8196（冷启约 20 分钟）"
    cd /work/Strata && setsid bash -c './terminal/strata.py serve --profile terminal/strata-x41-preview-iq4xs-q6k.json --host 0.0.0.0 --port 8196' >/tmp/rsi-autoloop-serve.log 2>&1 &
    ;;
esac

# ④ 采集（record.sh 内部等就绪上限 30 分钟; 冷启全程 >30min 时本轮会超时但下轮接着采）
json_state "collecting" "record.sh ${TAG}"
bash "$SCRIPTS/record.sh" "$PROFILE" "$TAG"
RC=$?

# ⑤ 渲染 + 看板数据更新
RSI_JUDGE_URL="${RSI_JUDGE_URL:-}"   # NPU2 Qwen3-1.7B 裁判(rsi-judge-npu 容器宿主机 :8170)
if [ -z "$RSI_JUDGE_URL" ] && curl -sS -m 2 http://172.17.0.1:8170/v1/models >/dev/null 2>&1; then
  RSI_JUDGE_URL="http://172.17.0.1:8170"
fi
RSI_JUDGE_URL="$RSI_JUDGE_URL" python3 "$SCRIPTS/render.py"
if [ $RC -eq 0 ]; then
  json_state "ok" "采集完成 tag=${TAG}"
else
  json_state "collect-timeout" "record.sh rc=${RC}(服务未在窗口内就绪或锚点失败), 下轮重试"
fi
exit 0
