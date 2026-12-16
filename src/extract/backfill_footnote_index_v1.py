# -*- coding: utf-8 -*-
"""回填脚注归属：为 anchors_v1.csv 的脚注锚点补 footnote_index / footnote_fn_id。

问题：anchors_v1.csv 只有 char_start/char_end/citation_span，没有脚注块标识。
1,697 个脚注锚点中 311 个（18.3%）的偏移在多个脚注块上同时成立，
仅凭表内字段无法判定归属（见 results/tables/week4_boundary_review_2026-12-07/A1b_footnote_locator_ambiguity.csv）。

方法（不使用任何人工规则猜测）：
  src/extract/extract_anchors.py 对每个段落先抽正文、再按 footnotes[] 顺序逐块抽取，
  anchor_id 的序号即该顺序。因此同一段落内脚注锚点的块归属必须是一个
  **保序分配**：块序号随锚点序号单调不减，同一块内锚点起点严格递增。
  对每个段落枚举所有满足「切片 == citation_span」的保序分配：
    - 解数为 1 → 归属唯一确定（即使偏移层面有多个候选）；
    - 解数 > 1 → 记为 ambiguous_order，不猜，footnote_index 留空；
    - 解数 = 0 → 记为 unlocatable，留空并进异常表。
  这不是启发式排序，而是把抽取顺序当作约束求解；唯一性由枚举给出。

输出：
  data/anchors/anchors_v2.csv                     v1 全部列 + 4 列脚注归属（3,155 行，行序与 anchor_id 不变）
  results/tables/week4_footnote_index_backfill_2026-12-07/
      A1c_footnote_index_backfill.csv             1,697 条脚注锚点的归属与候选
      A1c_paragraph_solutions.csv                 795 个段落的解数统计
      A1c_verification.json                       逐条切片复核与 v1/v2 一致性
      A1c_summary.json                            汇总数字
      README.md / SHA256SUMS.txt

用法：
  python src/extract/backfill_footnote_index_v1.py            # 生成
  python src/extract/backfill_footnote_index_v1.py --check    # 只校验，不写文件
"""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANCHORS = ROOT / "data" / "anchors" / "anchors_v1.csv"
PARSED = ROOT / "data" / "parsed" / "parsed_v1.jsonl"
OUT_CSV = ROOT / "data" / "anchors" / "anchors_v2.csv"
OUT_DIR = ROOT / "results" / "tables" / "week4_footnote_index_backfill_2026-12-07"

NEW_COLS = ["footnote_index", "footnote_fn_id", "footnote_locator_status",
            "footnote_n_candidates", "footnote_candidates"]


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def load_parsed() -> dict:
    parsed = {}
    with open(PARSED, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            parsed[(r["doc_id"], str(r["para_id"]))] = r
    return parsed


def offset_candidates(cs: int, ce: int, span: str, blocks: list[str]) -> list[int]:
    """仅凭偏移与片段，能命中的脚注块序号。"""
    return [j for j, t in enumerate(blocks)
            if 0 <= cs <= ce <= len(t) and t[cs:ce] == span]


def solve_paragraph(starts: list[int], ends: list[int], spans: list[str],
                    blocks: list[str]) -> tuple[list[int] | None, int]:
    """求所有保序分配，返回 (第一个解, 解数上限 2)。"""
    n, m = len(spans), len(blocks)
    if n == 0:
        return [], 1
    match = [[0 <= starts[i] <= ends[i] <= len(blocks[j]) and blocks[j][starts[i]:ends[i]] == spans[i]
              for j in range(m)] for i in range(n)]

    @lru_cache(maxsize=None)
    def go(i: int, j: int) -> tuple[int, tuple]:
        if not match[i][j]:
            return 0, ()
        if i == n - 1:
            return 1, (j,)
        total, first = 0, ()
        for j2 in range(j, m):
            if j2 == j and starts[i + 1] <= starts[i]:
                continue  # 同一块内必须按起点递增
            c, sol = go(i + 1, j2)
            if c:
                total = min(2, total + c)
                if not first:
                    first = (j,) + sol
        return total, first

    total, first = 0, ()
    for j in range(m):
        c, sol = go(0, j)
        if c:
            total = min(2, total + c)
            if not first:
                first = sol
    return (list(first) if first else None), total


def build(anchors: pd.DataFrame, parsed: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    anchors = anchors.copy()
    anchors["_seq"] = anchors["anchor_id"].str.extract(r"#(\d+)$").astype(int)
    rows, para_rows, problems = [], [], []

    for (doc, para), grp in anchors.groupby(["doc_id", "para_id"], sort=False):
        grp = grp.sort_values("_seq")
        fn = grp[[is_true(v) for v in grp["in_footnote"]]]
        if fn.empty:
            continue
        rec = parsed.get((doc, str(para)))
        if rec is None:
            problems.append({"doc_id": doc, "para_id": para, "issue": "paragraph_not_parsed"})
            continue
        blocks = [f.get("text") or "" for f in (rec.get("footnotes") or [])]
        fn_ids = [f.get("fn_id") or "" for f in (rec.get("footnotes") or [])]
        starts = [int(v) for v in fn["char_start"]]
        ends = [int(v) for v in fn["char_end"]]
        spans = [str(v) for v in fn["citation_span"]]
        cands = [offset_candidates(starts[i], ends[i], spans[i], blocks) for i in range(len(spans))]
        sol, n_sol = solve_paragraph(starts, ends, spans, blocks)

        # 状态按锚点给，不按段落给：同一段落里偏移唯一的锚点仍是 unique_by_offset
        if sol is None:
            para_status, idx = "unlocatable", [None] * len(spans)
        elif n_sol == 1:
            idx = sol
            para_status = ("resolved_by_order" if any(len(c) > 1 for c in cands)
                           else "unique_by_offset")
        else:
            para_status, idx = "ambiguous_order", [None] * len(spans)
            problems.append({"doc_id": doc, "para_id": para,
                             "issue": f"multiple_monotone_assignments n={n_sol}"})

        para_rows.append({
            "doc_id": doc, "para_id": para, "n_footnote_anchors": len(spans),
            "n_blocks": len(blocks), "n_solutions_capped": n_sol,
            "n_anchors_with_multiple_offset_candidates": sum(1 for c in cands if len(c) > 1),
            "para_status": para_status,
        })
        for i, (_, row) in enumerate(fn.iterrows()):
            j = idx[i]
            if j is None:
                status = para_status
            elif len(cands[i]) > 1:
                status = "resolved_by_order"
            else:
                status = "unique_by_offset"
            rows.append({
                "anchor_id": row.anchor_id, "doc_id": doc, "para_id": para,
                "citation_span": spans[i],
                "in_footnote": True,
                "offset_candidates": "|".join(str(x) for x in cands[i]),
                "n_offset_candidates": len(cands[i]),
                "footnote_index": "" if j is None else j,
                "footnote_fn_id": "" if j is None else fn_ids[j],
                "footnote_locator_status": status,
                "slice_matches_span": ("" if j is None else
                                       blocks[j][starts[i]:ends[i]] == spans[i]),
                "assigned_block_text_head": "" if j is None else blocks[j][:120],
            })

    fn_df = pd.DataFrame(rows)
    para_df = pd.DataFrame(para_rows)
    return fn_df, para_df, problems


def attach(anchors: pd.DataFrame, fn_df: pd.DataFrame) -> pd.DataFrame:
    anchors = anchors.copy()
    anchors["_seq"] = anchors["anchor_id"].str.extract(r"#(\d+)$").astype(int)
    m = fn_df.set_index("anchor_id")
    out = []
    for row in anchors.itertuples():
        fn = is_true(row.in_footnote)
        rec = {
            "footnote_index": "", "footnote_fn_id": "",
            "footnote_locator_status": "not_applicable_body" if not fn else "",
            "footnote_n_candidates": "", "footnote_candidates": "",
        }
        if fn and row.anchor_id in m.index:
            e = m.loc[row.anchor_id]
            rec.update({
                "footnote_index": e["footnote_index"],
                "footnote_fn_id": e["footnote_fn_id"],
                "footnote_locator_status": e["footnote_locator_status"],
                "footnote_n_candidates": int(e["n_offset_candidates"]),
                "footnote_candidates": e["offset_candidates"],
            })
        out.append(rec)
    for c in NEW_COLS:
        anchors[c] = [r[c] for r in out]
    return anchors.drop(columns=["_seq"])


def verify(v2: pd.DataFrame, parsed: dict) -> dict:
    """逐条复核：每个有 footnote_index 的锚点，其片段都能在该块原文上精确取回。"""
    ok = bad = 0
    bad_rows = []
    for row in v2.itertuples():
        if not is_true(row.in_footnote) or row.footnote_index == "":
            continue
        rec = parsed.get((row.doc_id, str(row.para_id)))
        if rec is None:
            bad += 1; bad_rows.append({"anchor_id": row.anchor_id, "why": "no_paragraph"}); continue
        blocks = rec.get("footnotes") or []
        j = int(row.footnote_index)
        if j >= len(blocks):
            bad += 1; bad_rows.append({"anchor_id": row.anchor_id, "why": "index_out_of_range"}); continue
        t = blocks[j].get("text") or ""
        if t[int(row.char_start):int(row.char_end)] == str(row.citation_span):
            ok += 1
        else:
            bad += 1; bad_rows.append({"anchor_id": row.anchor_id, "why": "slice_mismatch"})
    return {"verified_exact": ok, "verified_failed": bad, "failures": bad_rows[:20]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验已有输出，不重写")
    ap.add_argument("--input", type=str, default=str(ANCHORS),
                    help="输入锚点表路径（默认 anchors_v1.csv）")
    ap.add_argument("--output", type=str, default=str(OUT_CSV),
                    help="输出锚点表路径（默认 anchors_v2.csv）")
    ap.add_argument("--label", type=str, default="v2",
                    help="版本标签，用于结果目录名与 summary（默认 v2）")
    args = ap.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    anchors = pd.read_csv(input_path, dtype={"para_id": str})
    parsed = load_parsed()

    if args.check:
        if not output_path.exists():
            print(f"输出 {output_path} 不存在，先运行不带 --check 的版本")
            return 1
        v2 = pd.read_csv(output_path, dtype={"para_id": str})
        res = verify(v2, parsed)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0 if res["verified_failed"] == 0 else 2

    fn_df, para_df, problems = build(anchors, parsed)
    v2 = attach(anchors, fn_df)
    res = verify(v2, parsed)

    # 原始列一致性
    same_shape = len(v2) == len(anchors) and list(v2["anchor_id"]) == list(anchors["anchor_id"])
    orig_cols = list(anchors.columns)

    def cell(col: pd.Series) -> pd.Series:
        return col.astype("object").where(col.notna(), "").astype(str)

    v1v2_equal = bool(all((cell(v2[c]) == cell(anchors[c])).all() for c in orig_cols))

    status_counts = v2["footnote_locator_status"].value_counts().to_dict()
    fn = v2[[is_true(v) for v in v2["in_footnote"]]]
    summary = {
        "generated": "2026-12-07",
        "source_anchors": str(input_path),
        "output_anchors": str(output_path),
        "version_label": args.label,
        "anchors_total": int(len(v2)),
        "body_anchors": int((~v2["in_footnote"].map(is_true)).sum()),
        "footnote_anchors": int(len(fn)),
        "status_counts": {k: int(v) for k, v in status_counts.items()},
        "resolved_by_order": int((v2["footnote_locator_status"] == "resolved_by_order").sum()),
        "unique_by_offset": int((v2["footnote_locator_status"] == "unique_by_offset").sum()),
        "still_unresolved": int((v2["footnote_locator_status"].isin(["ambiguous_order", "unlocatable"])).sum()),
        "paragraphs_with_footnote_anchors": int(len(para_df)),
        "paragraphs_with_single_solution": int((para_df["n_solutions_capped"] == 1).sum()),
        "paragraphs_with_multiple_solutions": int((para_df["n_solutions_capped"] > 1).sum()),
        "anchors_with_multiple_offset_candidates": int((fn_df["n_offset_candidates"] > 1).sum()),
        "distinct_fn_ids_assigned": int(fn["footnote_fn_id"].nunique()),
        "verification": {k: v for k, v in res.items() if k != "failures"},
        "failures": res["failures"],
        "input_row_order_preserved": bool(same_shape),
        "input_original_columns_unchanged": v1v2_equal,
        "problems": problems[:20],
    }

    v2.to_csv(output_path, index=False, encoding="utf-8")
    out_dir = ROOT / "results" / "tables" / f"week4_footnote_index_{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fn_df.to_csv(out_dir / "A1c_footnote_index_backfill.csv", index=False, encoding="utf-8")
    para_df.to_csv(out_dir / "A1c_paragraph_solutions.csv", index=False, encoding="utf-8")
    (out_dir / "A1c_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "A1c_verification.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = []
    for f in sorted(out_dir.glob("*")):
        if f.name.startswith("SHA256SUMS") or f.is_dir():
            continue
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({k: summary[k] for k in [
        "anchors_total", "footnote_anchors", "unique_by_offset", "resolved_by_order",
        "still_unresolved", "paragraphs_with_footnote_anchors",
        "paragraphs_with_single_solution", "input_row_order_preserved",
        "input_original_columns_unchanged", "verification"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
