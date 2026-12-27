#!/bin/bash
# RSI 采集脚本 — 跑锚点 greedy 集 + 采指标，输出看板行模板 + 锚点输出存档。
# 用法:
#   tools/rsi/record.sh <profile.json> [标签]     # 采集一轮
#   tools/rsi/record.sh --view                    # 列出历史采集
# 依赖: 服务已在 profile 端口运行（会等待就绪, 上限 30 分钟）; curl / python3 / md5sum。
# 产出: /tmp/rsi/<date>-<tag>/ 下 anchor-*.txt + summary.txt; 终端打印看板行模板。
set -u

# ---- 锚点集 v1（与 RSI-BOARD.md 「锚点 prompt 集」严格同源, 勿单独改动）----
ANCHOR_1='帮我设计一个基于HTML5 Canvas的交互式"日食月食模拟器"，要求：1. 左侧为太阳系俯视图，2. 右侧为地球局部视角'
ANCHOR_1_MAX=150
ANCHOR_2='Count from 1 to 20, then explain in one sentence what prime numbers are.'
ANCHOR_2_MAX=150
ANCHOR_3='一个笼子里有鸡和兔，共35个头94只脚，问鸡兔各几只？请给出推理过程。'
ANCHOR_3_MAX=250

PORT=0
MODEL=""
PROFILE=""
TAG=""

wait_ready() {
  local deadline=$(( $(date +%s) + 1800 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    local h
    h=$(curl -sS -m 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)
    case "$h" in *'"loaded": true'*) return 0;; esac
    sleep 5
  done
  echo "ERROR: 服务 ${PORT} 在 30 分钟内未就绪" >&2
  return 1
}

if [ "${1:-}" = "--view" ]; then
  ls -1t /tmp/rsi/ 2>/dev/null | head -30
  exit 0
fi

PROFILE="${1:-}"
TAG="${2:-run}"
[ -z "$PROFILE" ] && { echo "用法: $0 <profile.json> [标签] | --view" >&2; exit 1; }
[ -f "$PROFILE" ] || { echo "ERROR: profile 不存在: $PROFILE" >&2; exit 1; }

# 从 profile 解析 port / model_name（python3 保证 JSON 转义正确）
read -r PORT MODEL < <(python3 - "$PROFILE" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("port", 0), d.get("model_name", "model"))
PY
)
PORT="${PORT:-0}"; MODEL="${MODEL:-model}"
[ "$PORT" -gt 0 ] 2>/dev/null || { echo "ERROR: profile 缺 port" >&2; exit 1; }

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="/tmp/rsi/${STAMP}-${TAG}"
mkdir -p "$OUT"
echo "[rsi] profile=$PROFILE port=$PORT model=$MODEL out=$OUT"

# ---- VRAM 基线（请求前）----
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1 > "$OUT/vram-before.txt" || true

echo "[rsi] 等待服务就绪（每 5s 探 /health, 上限 30 分钟, 冷启约 20 分钟）..."
wait_ready || exit 1
echo "[rsi] 服务就绪: $(date '+%F %T')"

# ---- 跑锚点集（stream:false, temperature=0）----
run_anchor() {  # $1=编号 $2=prompt $3=max_tokens
  local body
  body=$(python3 - "$MODEL" "$2" "$3" <<'PY'
import json, sys
print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": sys.argv[2]}], "max_tokens": int(sys.argv[3]), "temperature": 0, "stream": False}, ensure_ascii=False))
PY
)
  local t0=$(date +%s.%N)
  curl -sS -m 900 "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$body" \
    > "$OUT/resp-$1.json" 2>"$OUT/curl-$1.err" || { echo "[rsi] anchor-$1 请求失败"; return 1; }
  local t1=$(date +%s.%N)
  local usage
  usage=$(python3 - "$OUT/resp-$1.json" "$t0" "$t1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
u = d.get("usage", {})
t = d.get("timings", {})
comp = u.get("completion_tokens", 0)
el = float(sys.argv[3]) - float(sys.argv[2])
tok_s = t.get("predicted_per_second") or ((comp / el) if (comp and el > 0) else 0.0)
ttft = ""  # 引擎 timings 无 TTFT 分项; 以 prompt_ms 近似（含 prefill）
if t.get("prompt_ms") is not None:
    ttft = f"{t['prompt_ms']/1000:.1f}s"
print(f"{comp}\t{el:.1f}\t{tok_s}\t{ttft}")
PY
) || { echo "[rsi] anchor-$1 解析失败（响应异常）"; return 1; }
  python3 - "$OUT/resp-$1.json" > "$OUT/anchor-$1.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
sys.stdout.write(d.get("choices", [{}])[0].get("message", {}).get("content", ""))
PY
  local hash8
  hash8=$(md5sum "$OUT/anchor-$1.txt" | cut -c1-8)
  IFS=$'\t' read -r comp elapsed tps ttft <<< "$usage"
  printf '| anchor-%s | %s tok | %ss | %s tok/s | prompt %s | %s |\n' "$1" "$comp" "$elapsed" "$tps" "$ttft" "$hash8" >> "$OUT/summary.txt"
  echo "[rsi] anchor-$1: ${comp} tok / ${elapsed}s = ${tps} tok/s, md5=${hash8}"
}

{
  echo "# RSI 采集 ${STAMP}-${TAG}"
  echo "- profile: ${PROFILE}"
  echo "- vram before: $(cat "$OUT/vram-before.txt" 2>/dev/null || echo n/a)"
  echo ""
  echo "| 锚点 | 生成长度 | 耗时(含TTFT) | decode tok/s | prefill | 输出 md5-8 |"
  echo "|---|---|---|---|---|---|"
} > "$OUT/summary.txt"

run_anchor 1 "$ANCHOR_1" "$ANCHOR_1_MAX"
run_anchor 2 "$ANCHOR_2" "$ANCHOR_2_MAX"
run_anchor 3 "$ANCHOR_3" "$ANCHOR_3_MAX"

# ---- VRAM 峰值（请求后）+ /metrics 快照（TTFT/GPU util/温度/功耗/PCIe/drafts/缓存）----
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1 > "$OUT/vram-after.txt" || true
curl -sS -m 5 "http://127.0.0.1:${PORT}/metrics" > "$OUT/metrics.json" 2>/dev/null || true

{
  echo ""
  echo "vram after: $(cat "$OUT/vram-after.txt" 2>/dev/null || echo n/a)"
  python3 - "$OUT/metrics.json" <<'PY' 2>/dev/null || true
import json, sys
m = json.load(open(sys.argv[1]))
hw = m.get("hardware", {})
reqs = m.get("requests", [])
live = m.get("live", {})
print(f"- hardware: gpu_util={hw.get('gpu_util')}% temp={hw.get('gpu_temp')}C power={hw.get('gpu_power')}/{hw.get('gpu_power_limit')}W pcie=x{hw.get('gpu_pcie_width')}@gen{hw.get('gpu_pcie_gen')} (max x{hw.get('gpu_pcie_width_max')}@gen{hw.get('gpu_pcie_gen_max')}) cpu={hw.get('cpu')}% ram={round(hw.get('ram_used',0)/2**30)}/{round(hw.get('ram_total',0)/2**30)}G")
if reqs:
    r = reqs[0]   # 最近一次请求（本锚点末尾）
    print(f"- last_req: ttft={r.get('first_engine_token_s')}s prompt_ms={r.get('prompt_ms')} decode_tok_s={r.get('decode_tok_s')} drafts={r.get('drafts_offered')}/{r.get('drafts_accepted')} reused={r.get('reused')}/{r.get('prompt_tokens')} reasoning_recov={r.get('reasoning_recoveries')}")
print(f"- live_mean: tok_s_mean={live.get('tok_s_mean')} prefill_mean={live.get('prefill_tok_s_mean')}")
eng = m.get("engine", {})
print(f"- engine: kv={eng.get('kv')} kv_resident={eng.get('kv_resident')} expert_slots={eng.get('expert_slots')} vram_experts={eng.get('ram_experts','-')}/cpu_experts={eng.get('cpu_experts','-')} drafting={eng.get('drafting')}")
PY
} >> "$OUT/summary.txt"

echo ""
echo "==== 看板行模板（人工补: 事件/commit/漂移判定/备注后粘进 RSI-BOARD.md）===="
echo "| $(date +%F) | <事件> | <二进制md5-8/commit> | e? | <tok/s 中位> | <TTFT> | <VRAM> | <不变/漂移/降级/—> | <备注> |"
echo ""
echo "==== summary ===="
cat "$OUT/summary.txt"
