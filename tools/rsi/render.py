#!/usr/bin/env python3
# RSI render: 把 /tmp/rsi/*/ 采集存档渲染成 dashboard 用的 rsi-data.json + 追加事件 JSONL。
# 输入: /tmp/rsi/<stamp>-<tag>/{resp-N.json,vram-*.txt,summary.txt}
# 输出: /tmp/rsi/public/rsi-data.json（前端 fetch）+ /tmp/rsi/events.jsonl（事件流水）
# 用法: render.py [--scan]   # --scan 全量重扫（首次/修复后）; 默认增量
import json, sys, os, glob, hashlib, time

RSI_DIR = "/tmp/rsi"
PUB_DIR = os.path.join(RSI_DIR, "public")
EVENTS = os.path.join(RSI_DIR, "events.jsonl")
DATA = os.path.join(PUB_DIR, "rsi-data.json")
JUDGE_URL = os.environ.get("RSI_JUDGE_URL", "")   # 如 http://127.0.0.1:8170 （NPU2 Qwen3-1.7B）
ANCHOR_PROMPTS = {
    1: "帮我设计一个基于HTML5 Canvas的交互式\"日食月食模拟器\"（中文设计类）",
    2: "Count from 1 to 20, then explain prime numbers（英文计数+定义）",
    3: "鸡兔同笼：35头94脚，求鸡兔各几只（中文数学推理）",
}

def judge_drift(anchor, text_a, text_b):
    """调 NPU 裁判模型判两段锚点输出是否语义等价; 失败返回 None（不阻塞主流程）"""
    if not JUDGE_URL:
        return None
    import urllib.request
    body = json.dumps({
        "model": "qwen3-judge",
        "messages": [
            {"role": "system", "content": "你是语义等价裁判。输出严格 JSON，不要思考过程。"},
            {"role": "user", "content":
                f"同一个 prompt（{ANCHOR_PROMPTS.get(anchor, anchor)}）下模型的两次 greedy 输出。"
                f"判断语义是否等价（同样的内容/结论/结构=equivalent；实质差异=different；无法判断=unclear）。"
                f"只输出 {{\"verdict\": \"equivalent|different|unclear\", \"confidence\": 0.0-1.0, \"reason\": \"一句话\"}}\n\n"
                f"输出A（前轮）:\n{text_a[:1500]}\n\n输出B（本轮）:\n{text_b[:1500]}"}],
        "max_tokens": 150, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    try:
        req = urllib.request.Request(JUDGE_URL + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        t0 = time.time()
        d = json.load(urllib.request.urlopen(req, timeout=60))
        c = d["choices"][0]["message"]["content"].strip()
        # 容错: 提取第一个 JSON 体
        if "{" in c:
            c = c[c.index("{"): c.rindex("}") + 1]
            j = json.loads(c)
            return {"verdict": j.get("verdict"), "confidence": j.get("confidence"),
                    "reason": (j.get("reason") or "")[:100], "latency_s": round(time.time() - t0, 1)}
    except Exception as e:
        return {"verdict": "error", "confidence": 0, "reason": str(e)[:100], "latency_s": None}
    return None

def event_key(stamp, tag, anchor):
    return f"{stamp}-{tag}#a{anchor}"

def load_events():
    done = set()
    if os.path.exists(EVENTS):
        for line in open(EVENTS):
            try:
                e = json.loads(line)
                done.add(event_key(e["stamp"], e["tag"], e["anchor"]))
            except Exception:
                pass
    return done

def parse_round(d):
    """一个采集目录 → 3 个 anchor 事件 dict"""
    stamp_tag = os.path.basename(d.rstrip("/"))
    try:
        stamp, tag = stamp_tag.rsplit("-", 1)
        # tag 可能含连字符: stamp=YYYYMMDD-HHMMSS 固定 15 字符
        stamp = stamp_tag[:15]
        tag = stamp_tag[16:]
    except ValueError:
        stamp, tag = stamp_tag, ""
    # 元信息: 从 summary.txt 头部读 profile/vram
    meta = {}
    try:
        for ln in open(os.path.join(d, "summary.txt")):
            if ln.startswith("- profile:"): meta["profile"] = ln.split(":",1)[1].strip()
            elif ln.startswith("- vram before:"): meta["vram_before"] = ln.split(":",1)[1].strip()
    except FileNotFoundError:
        pass
    # /metrics 快照 → 轮级硬件/TTFT 指标
    mf = os.path.join(d, "metrics.json")
    if os.path.exists(mf):
        try:
            m = json.load(open(mf))
            hw = m.get("hardware", {})
            reqs = m.get("requests", [])
            meta["gpu_util"] = hw.get("gpu_util"); meta["gpu_temp"] = hw.get("gpu_temp")
            meta["gpu_power"] = hw.get("gpu_power"); meta["cpu_pct"] = hw.get("cpu")
            meta["pcie_note"] = f"x{hw.get('gpu_pcie_width')}/x{hw.get('gpu_pcie_width_max')} gen{hw.get('gpu_pcie_gen')}/{hw.get('gpu_pcie_gen_max')}"
            if reqs:
                r0 = reqs[0]
                meta["last_ttft_s"] = r0.get("first_engine_token_s")
                meta["last_drafts"] = f"{r0.get('drafts_offered')}/{r0.get('drafts_accepted')}"
                meta["last_reused"] = f"{r0.get('reused')}/{r0.get('prompt_tokens')}"
            meta["drafting"] = m.get("engine", {}).get("drafting")
        except Exception:
            pass
    out = []
    for n in (1, 2, 3):
        f = os.path.join(d, f"resp-{n}.json")
        if not os.path.exists(f): continue
        try:
            r = json.load(open(f))
            if "error" in r or not r.get("choices"):
                continue   # 失败响应（引擎重启窗口等）: 不产生事件
            t = r.get("timings", {})
            u = r.get("usage", {})
            c = r["choices"][0]["message"]["content"]
            if not c or not u.get("completion_tokens"):
                continue   # 空输出（截断/挂掉）: 同样跳过
            out_text = c
            out.append({
                "key": event_key(stamp, tag, n),
                "ts": time.strftime("%Y-%m-%d %H:%M", time.strptime(stamp, "%Y%m%d-%H%M%S")),
                "stamp": stamp, "tag": tag, "anchor": n,
                "tok_s": t.get("predicted_per_second"),
                "prefill_tok_s": t.get("prompt_per_second"),
                "prompt_ms": t.get("prompt_ms"),
                "ttft_s": meta.get("last_ttft_s") if n == 3 else None,
                "completion_tokens": u.get("completion_tokens"),
                "md5_8": hashlib.md5(c.encode()).hexdigest()[:8],
                "draft_accepted": t.get("draft_n_accepted"),
                "draft_n": t.get("draft_n"),
                "text": out_text,   # 裁判比对用; jsonl 落盘、不出看板
            })
        except Exception:
            continue
    return out, meta

def drift_verdicts(events):
    """按 (anchor) 分组, 时间序; 与前一轮比 md5 → drift: same/drift/first
    配置 tag 不同的轮次不互比（隔离配置臂 vs 默认配置臂）。md5 漂移时若 NPU 裁判可用,
    追加语义裁决 judge 字段（不同配置臂的漂移本来就是预期, 判 unclear 由人裁决）。"""
    by_anchor = {}
    for e in events:
        by_anchor.setdefault(e["anchor"], []).append(e)
    judged = 0
    for k, evs in by_anchor.items():
        evs.sort(key=lambda e: e["stamp"])
        prev = None
        for e in evs:
            if prev is None:
                e["drift"] = "first"
            elif prev["tag"] != e["tag"]:
                e["drift"] = "config-arm"   # 不同配置臂: 不按漂移解读
            else:
                same = e["md5_8"] == prev["md5_8"]
                e["drift"] = "same" if same else "drift"
                if not same and judged < 3:   # 每轮最多裁 3 起, 控 NPU 负载
                    j = judge_drift(e["anchor"], prev["text"], e["text"])
                    if j:
                        e["judge"] = j
                        judged += 1
            prev = e
    return events

def main():
    scan = "--scan" in sys.argv
    os.makedirs(PUB_DIR, exist_ok=True)
    rounds = sorted(glob.glob(os.path.join(RSI_DIR, "2*-*")))
    done = set() if scan else load_events()
    new_events = []
    metas = {}
    for d in rounds:
        if os.path.basename(d) == "public" or not os.path.isdir(d): continue
        evs, meta = parse_round(d)
        metas[os.path.basename(d)] = meta
        for e in evs:
            if e["key"] not in done:
                new_events.append(e)
    # 全量事件 = 旧 JSONL + 新
    all_events = []
    if not scan and os.path.exists(EVENTS):
        for line in open(EVENTS):
            try: all_events.append(json.loads(line))
            except Exception: pass
    if scan:
        # 全量重扫: 丢弃旧 JSONL 重算漂移
        all_events = [e for d in rounds if os.path.isdir(d)
                      for e in parse_round(d)[0]]
    else:
        all_events.extend(new_events)
        with open(EVENTS, "a") as f:
            for e in new_events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    all_events = drift_verdicts(all_events)
    pub_events = [{k: v for k, v in e.items() if k != "text"}
                  for e in sorted(all_events, key=lambda e: (e["stamp"], e["anchor"]))]
    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine_note": "8196 Xing4.1 e5 (dsv41)",
        "rounds": metas,
        "events": pub_events,
        "new_count": len(new_events),
    }
    with open(DATA, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"render: {len(all_events)} anchor-events total, {len(new_events)} new -> {DATA}")

if __name__ == "__main__":
    main()
