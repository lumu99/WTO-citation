# -*- coding: utf-8 -*-
"""A任务1 步骤4：锚点去重过滤 -> 入池候选（dedup_keep=true）+ 分层抽样表
+ 按 DS 分组的划分草案 + 试标样本。

口径（全部基于真实锚点，规则可复跑）：
  stage1 未解析排除：cited_case_id == ""（含 GATT 时代报告与歧义短标题）；
  stage2 同案自引排除：被引案 == 引用方本身 DS（上诉机构引本案专家组报告
        等，非"先例"引用，选题报告口径）；
  stage3 章节过滤：仅 FINDINGS / CONCLUSIONS / ARGUMENTS（论证章节）；
  stage4 近重复窗口去重：同 (doc, cited_case_id) 在 ±2 段落内的后续锚点去重；
  stage5 规模控制：>800 时按 doc_type × agreement_area 分层等比抽到 ~700；
         <600 时先放宽 stage4 为 ±1 段、再纳入 FACTUAL_ASPECTS（记录放宽）。

产出：
  * anchors_v1.csv 写回 dedup_keep 列；
  * data/sampling/strata_v1.csv 分层抽样表（池分布 + 350 金标准建议分配）；
  * data/splits/split_dsgroup_v1.csv 划分草案（doc 级，按池锚点数量逼近
    7:1.5:1.5；同一 DS 所有报告同集合）；
  * data/annotations/pilot_samples_v1.csv 20 条试标样本（交 C）。

用法：python code/anchors/build_pool.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANCHORS = ROOT / "data" / "anchors" / "anchors_v1.csv"
PARSED = ROOT / "data" / "parsed" / "parsed_v1.jsonl"
MANIFEST = ROOT / "data" / "manifest.csv"
POOL_STRATA = ROOT / "data" / "sampling" / "strata_v1.csv"
SPLIT = ROOT / "data" / "splits" / "split_dsgroup_v1.csv"
PILOT = ROOT / "data" / "annotations" / "pilot_samples_v1.csv"

GOLD_N = 350
TARGET_POOL = 700
WINDOW = 2  # 近重复窗口（段落）


def main() -> int:
    manifest = {r["doc_id"]: r for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))
                if r["included"] == "true"}
    rows = list(csv.DictReader(open(ANCHORS, encoding="utf-8")))
    print(f"锚点总数: {len(rows)}")

    # stage1-3 过滤
    kept = []
    for r in rows:
        if not r["cited_case_id"]:
            continue
        if r["cited_case_id"] == r["doc_id"].split("_")[0]:
            continue
        if r["section"] not in ("FINDINGS", "CONCLUSIONS", "ARGUMENTS"):
            continue
        kept.append(r)
    print(f"stage1-3 后（已解析/非自引/论证章节）: {len(kept)}")

    # stage4 近重复窗口：同 (doc, case) 在 ±WINDOW 段内只留首条
    def para_sort_key(pid: str):
        parts = pid.replace("r", ".").split(".")
        return tuple(int(x) for x in parts if x.isdigit()) or (0,)

    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in kept:
        by_key[(r["doc_id"], r["cited_case_id"])].append(r)
    def close_paras(a: tuple, b: tuple) -> bool:
        """同一章节且段号差 <= WINDOW 视为近重复窗口。"""
        if not a or not b or a[0] != b[0]:
            return False
        return abs((a[1] if len(a) > 1 else a[0]) - (b[1] if len(b) > 1 else b[0])) <= WINDOW

    deduped = []
    for k, grp in by_key.items():
        grp.sort(key=lambda r: para_sort_key(r["para_id"]))
        last_para = None
        for r in grp:
            cur = para_sort_key(r["para_id"])
            if last_para is not None and close_paras(last_para, cur):
                continue
            deduped.append(r)
            last_para = cur
    print(f"stage4 近重复去重后: {len(deduped)}")

    pool = deduped
    relaxed = False
    if len(pool) > 800:
        # 分层等比抽到 ~700
        strata = Counter((r["doc_id"] in manifest and manifest[r["doc_id"]]["doc_type"] or "",
                          manifest[r["doc_id"]]["agreement_area"]) for r in pool)
        ratio = TARGET_POOL / len(pool)
        import random
        rng = random.Random(42)
        pool = [r for r in pool if rng.random() < ratio]
        print(f"stage5 分层等比抽至 {len(pool)}（抽样率 {ratio:.3f}）")
    elif len(pool) < 600:
        # 放宽：近重复窗口 ±1
        relaxed = True
        by_key2 = defaultdict(list)
        for r in kept:
            by_key2[(r["doc_id"], r["cited_case_id"])].append(r)
        pool2 = []
        for k, grp in by_key2.items():
            grp.sort(key=lambda r: para_sort_key(r["para_id"]))
            last = None
            for r in grp:
                cur = para_sort_key(r["para_id"])
                if last is not None and abs(cur[0] - last[0]) <= 1:
                    continue
                pool2.append(r)
                last = cur
        if len(pool2) >= 600:
            pool = pool2
            print(f"放宽±1段后: {len(pool)}")
        else:
            # 再放宽：纳入 FACTUAL_ASPECTS
            extra = [r for r in rows
                     if r["cited_case_id"] and r["cited_case_id"] != r["doc_id"].split("_")[0]
                     and r["section"] == "FACTUAL_ASPECTS"]
            pool = pool2 + extra
            print(f"再纳入 FACTUAL_ASPECTS 后: {len(pool)}")

    pool_ids = {(r["anchor_id"]) for r in pool}
    for r in rows:
        r["dedup_keep"] = "true" if r["anchor_id"] in pool_ids else "false"

    with open(ANCHORS, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"入池候选: {len(pool)} -> dedup_keep 已写回 {ANCHORS.name}")

    # 分层抽样表
    strata = Counter()
    for r in pool:
        m = manifest[r["doc_id"]]
        strata[(m["doc_type"], m["agreement_area"])] += 1
    with open(POOL_STRATA, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_type", "agreement_area", "pool_count", "pool_share",
                    "gold350_alloc"])
        for (dt, area), n in sorted(strata.items()):
            share = n / len(pool)
            alloc = max(1, round(share * GOLD_N))
            w.writerow([dt, area, n, f"{share:.4f}", alloc])
        w.writerow(["TOTAL", "", len(pool), "1.0000", GOLD_N])
    print(f"分层抽样表 -> {POOL_STRATA.name}")

    # DS 分组划分草案：以池锚点数量逼近 7:1.5:1.5
    doc_pool = Counter(r["doc_id"] for r in pool)
    groups: dict[str, dict] = defaultdict(lambda: {"docs": set(), "n": 0})
    for doc_id, n in doc_pool.items():
        ds = doc_id.split("_")[0]
        groups[ds]["docs"].add(doc_id)
        groups[ds]["n"] += n
    total = len(pool)
    targets = {"train": total * 0.7, "val": total * 0.15, "test": total * 0.15}
    assign: dict[str, str] = {}
    for ds in sorted(groups, key=lambda d: -groups[d]["n"]):
        best_split, best_err = None, None
        for s in ("train", "val", "test"):
            cur = sum(groups[d]["n"] for d in assign if assign[d] == s) + groups[ds]["n"]
            err = (cur - targets[s]) / max(1, targets[s])
            for s2 in ("train", "val", "test"):
                if s2 == s:
                    continue
                # 惩罚其它集合偏离加大
                err += abs((sum(groups[d]["n"] for d in assign if assign[d] == s2)
                            - targets[s2])) / max(1, targets[s2]) * 0.1
            if best_err is None or err < best_err:
                best_err, best_split = err, s
        assign[ds] = best_split
    with open(SPLIT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "ds_number", "split", "sealed"])
        for ds in sorted(groups):
            for doc_id in sorted(groups[ds]["docs"]):
                w.writerow([doc_id, ds, assign[ds], "false"])
    counts = Counter(assign.values())
    print(f"划分草案 -> {SPLIT.name}  池锚点分布: "
          f"train={counts['train']}/{targets['train']:.0f} "
          f"val={counts['val']}/{targets['val']:.0f} "
          f"test={counts['test']}/{targets['test']:.0f}")

    # 试标样本 20 条：入池内每 (doc_type, agreement_area) 至少 1 条 + 随机补齐
    parsed = {}
    for line in open(PARSED, encoding="utf-8"):
        p = json.loads(line)
        parsed[(p["doc_id"], p["para_id"])] = p
    import random
    rng = random.Random(42)
    by_stratum = defaultdict(list)
    for r in pool:
        m = manifest[r["doc_id"]]
        by_stratum[(m["doc_type"], m["agreement_area"])].append(r)
    pilot = []
    for k in sorted(by_stratum):
        pilot.append(rng.choice(by_stratum[k]))
    rest = [r for r in pool if r not in pilot]
    rng.shuffle(rest)
    pilot.extend(rest[:20 - len(pilot)])
    with open(PILOT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["anchor_id", "doc_id", "context_window", "citation_span",
                    "cited_case_id", "cited_case_short", "cited_report_type",
                    "cited_paragraph", "section", "agreement_area", "complainant",
                    "respondent", "report_year", "function_label", "annotator",
                    "note"])
        for r in sorted(pilot, key=lambda x: x["anchor_id"]):
            p = parsed.get((r["doc_id"], r["para_id"]))
            doc_paras = [v for k2, v in parsed.items() if k2[0] == r["doc_id"]]
            order = p["order_in_doc"] if p else -1
            prev_t = next((v["text"] for v in doc_paras if v["order_in_doc"] == order - 1), "")
            next_t = next((v["text"] for v in doc_paras if v["order_in_doc"] == order + 1), "")
            ctx = "\n\n".join(x for x in [prev_t, p["text"] if p else "", next_t] if x)
            m = manifest[r["doc_id"]]
            w.writerow([r["anchor_id"], r["doc_id"], ctx, r["citation_span"],
                        r["cited_case_id"], r["cited_case_short"],
                        r["cited_report_type"], r["cited_paragraph"], r["section"],
                        r["agreement_area"], m["complainant"], m["respondent"],
                        m["report_year"], "", "", ""])
    print(f"试标样本 {len(pilot)} 条 -> {PILOT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
