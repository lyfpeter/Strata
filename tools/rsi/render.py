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
    out = []
    for n in (1, 2, 3):
        f = os.path.join(d, f"resp-{n}.json")
        if not os.path.exists(f): continue
        try:
            r = json.load(open(f))
            t = r.get("timings", {})
            u = r.get("usage", {})
            c = r["choices"][0]["message"]["content"]
            out.append({
                "key": event_key(stamp, tag, n),
                "ts": time.strftime("%Y-%m-%d %H:%M", time.strptime(stamp, "%Y%m%d-%H%M%S")),
                "stamp": stamp, "tag": tag, "anchor": n,
                "tok_s": t.get("predicted_per_second"),
                "prefill_tok_s": t.get("prompt_per_second"),
                "prompt_ms": t.get("prompt_ms"),
                "completion_tokens": u.get("completion_tokens"),
                "md5_8": hashlib.md5(c.encode()).hexdigest()[:8],
                "draft_accepted": t.get("draft_n_accepted"),
                "draft_n": t.get("draft_n"),
            })
        except Exception:
            continue
    return out, meta

def drift_verdicts(events):
    """按 (anchor) 分组, 时间序; 与前一轮比 md5 → drift: same/drift/first"""
    by_anchor = {}
    for e in events:
        by_anchor.setdefault(e["anchor"], []).append(e)
    for k, evs in by_anchor.items():
        evs.sort(key=lambda e: e["stamp"])
        prev = None
        for e in evs:
            if prev is None:
                e["drift"] = "first"
            else:
                e["drift"] = "same" if e["md5_8"] == prev["md5_8"] else "drift"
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
    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine_note": "8196 Xing4.1 e5 (dsv41)",
        "rounds": metas,
        "events": sorted(all_events, key=lambda e: (e["stamp"], e["anchor"])),
        "new_count": len(new_events),
    }
    with open(DATA, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"render: {len(all_events)} anchor-events total, {len(new_events)} new -> {DATA}")

if __name__ == "__main__":
    main()
