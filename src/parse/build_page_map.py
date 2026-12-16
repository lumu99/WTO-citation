# -*- coding: utf-8 -*-
"""构建 PDF 页码映射：给每个段落和每条脚注标注它所在的 PDF 页码。

背景
----
parsed_v1.jsonl 不含页码（parse_reports.parse_doc 内部遍历 pno 但未写入输出）。
Web 证据页需要显示"官方 PDF 第 N 页 §X.Y"，因此需要这个侧车映射文件。

方法（文本搜索定位）
----
**不重新解析 PDF**（不同 PyMuPDF 版本/运行的块顺序差异会导致段落边界不一致）。
而是对 parsed_v1.jsonl 中的每个段落，取其文本的首尾片段，在 PDF 各页的文本里做
**归一化子串匹配**（移除空白与连字符后匹配，容忍换行与断词），定位所在物理页。

步骤：
  1. 用 parse_reports.body_start_page 确定正文起点（复用同一函数，与解析口径一致）。
  2. 对正文起点之后的每一页，提取全文并归一化（移除空白和连字符），缓存。
  3. 对每个段落：
     - start snippet = 文本前 60 字符 → 在各页归一化文本中搜索，找到则记录 page_start
     - end snippet   = 文本末 60 字符 → 同理找到 page_end
     - 搜索失败时逐步缩短 snippet（60→30→15）重试
  4. 对每条脚注：取脚注文本前 40 字符搜索定位。

印刷页号 vs 物理页号
--------------------
不同报告的页眉格式不同：DS344 用 "Page 1"，DS437 用 "- 11 -"，有的只有 "WT/DSxxx/R"。
本脚本同时提取：
  - page_pdf：物理页号（pno+1，PDF 查看器显示的页号，可用于 #page=N 跳转）
  - page_printed：从页眉提取的印刷页号（法律引用用的页号，可能为空）

输出（只读 data/，不修改 parsed_v1.jsonl）
-----------------------------------------
  data/parsed/para_page_map_v1.csv  — doc_id, para_id, order_in_doc, page_pdf_start, page_pdf_end, page_printed_start, page_printed_end
  data/parsed/fn_page_map_v1.csv    — doc_id, para_id, fn_id, page_pdf, page_printed
  results/tables/week4_page_map/summary.json

用法
----
  .venv/Scripts/python.exe src/parse/build_page_map.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_reports import body_start_page  # noqa: E402  只复用起点判定

RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"
PARSED = ROOT / "data" / "parsed" / "parsed_v1.jsonl"
OUT_PARA = ROOT / "data" / "parsed" / "para_page_map_v1.csv"
OUT_FN = ROOT / "data" / "parsed" / "fn_page_map_v1.csv"
OUT_SUMMARY = ROOT / "results" / "tables" / "week4_page_map" / "summary.json"

# 印刷页号提取：匹配 "Page 42"、"Page 42/127"、"- 42 -"
_PRINTED_PAGE_RE = re.compile(
    r"^(?:Page:?\s*(\d+)(?:\s*/\s*\d+)?|-\s*(\d+)\s*-)$",
    re.IGNORECASE,
)


def normalize(s: str) -> str:
    """移除所有空白与连字符类字符，转小写，用于跨行/跨页匹配。

    PDF 页文本有换行和断词连字符，parsed 段落文本是空格连接且已还原断词。
    归一化后两者可直接做子串匹配。
    """
    return re.sub(r"[\s\u2010-\u2015\u002D\u2212]+", "", s).lower()


def extract_printed_page(page_text: str) -> str:
    """从页面文本的前 6 个非空行里提取印刷页号；找不到返回空串。"""
    lines = [l.strip() for l in page_text.split("\n") if l.strip()]
    for line in lines[:6]:
        m = _PRINTED_PAGE_RE.match(line)
        if m:
            return m.group(1) or m.group(2)
    return ""


def build_page_index(doc: fitz.Document, body_start: int) -> tuple[list[str], list[str]]:
    """缓存正文区的归一化页文本和印刷页号。返回 (norm_pages, printed_pages)。"""
    norm_pages: list[str] = []
    printed_pages: list[str] = []
    for pno in range(doc.page_count):
        raw_text = doc[pno].get_text()
        norm_pages.append(normalize(raw_text))
        printed_pages.append(extract_printed_page(raw_text))
    return norm_pages, printed_pages


def search_page(norm_pages: list[str], snippet: str, body_start: int,
                snippet_len: int = 60, min_length: int = 15,
                para_page_hint: int = 0) -> int:
    """在 body_start 之后的页面里找包含 snippet 的页。返回 1-indexed page 或 0。

    搜索失败时逐步缩短 snippet 重试（snippet_len → 一半 → min_length）。
    当多个页面都命中时，若有 para_page_hint 则取离它最近的页（脚注通常在
    父段落同页或附近 1-2 页），否则取最早命中页。
    """
    lengths = []
    if snippet_len >= min_length:
        lengths.append(snippet_len)
    half = max(min_length, snippet_len // 2)
    if half not in lengths and half >= min_length:
        lengths.append(half)
    if min_length not in lengths:
        lengths.append(min_length)

    for length in lengths:
        if len(snippet) < length:
            length = len(snippet)
        if length < 8:
            break
        norm_snip = normalize(snippet[:length])
        if len(norm_snip) < 6:
            continue
        candidates = [pno + 1 for pno in range(body_start, len(norm_pages))
                      if norm_snip in norm_pages[pno]]
        if not candidates:
            continue
        if len(candidates) == 1:
            return candidates[0]
        # 多页命中：用 para_page_hint 就近消歧
        if para_page_hint:
            return min(candidates, key=lambda p: abs(p - para_page_hint))
        return candidates[0]  # 无 hint，取最早页
    return 0


def map_doc(pdf_path: str, doc_id: str, doc_type: str,
            v1_paras: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """对一个文档：搜索定位每个段落和脚注的页码。"""
    doc = fitz.open(pdf_path)
    body_start = body_start_page(doc)
    norm_pages, printed_pages = build_page_index(doc, body_start)

    para_rows: list[dict] = []
    fn_rows: list[dict] = []
    stats = {"paras": 0, "paras_found": 0, "paras_partial": 0, "paras_missing": 0,
             "fns": 0, "fns_found": 0, "fns_missing": 0}

    for rec in v1_paras:
        stats["paras"] += 1
        text = (rec.get("text") or "").strip()
        para_id = str(rec["para_id"])
        order = rec["order_in_doc"]

        if not text:
            para_rows.append({
                "doc_id": doc_id, "para_id": para_id, "order_in_doc": order,
                "page_pdf_start": 0, "page_pdf_end": 0,
                "page_printed_start": "", "page_printed_end": "",
            })
            stats["paras_missing"] += 1
            continue

        # 首片段定位 page_start
        page_start = search_page(norm_pages, text, body_start, 60)
        # 末片段定位 page_end
        end_snippet = text[-60:] if len(text) > 60 else text
        page_end = search_page(norm_pages, end_snippet, body_start, 60)

        # 如果 page_end < page_start（末片段在更早的页找到，可能是短文本重复），
        # 取 page_start 作为 page_end
        if page_end < page_start:
            page_end = page_start

        page_printed_start = printed_pages[page_start - 1] if page_start else ""
        page_printed_end = printed_pages[page_end - 1] if page_end else ""

        para_rows.append({
            "doc_id": doc_id, "para_id": para_id, "order_in_doc": order,
            "page_pdf_start": page_start, "page_pdf_end": page_end,
            "page_printed_start": page_printed_start,
            "page_printed_end": page_printed_end,
        })

        if page_start and page_end:
            stats["paras_found"] += 1
        elif page_start or page_end:
            stats["paras_partial"] += 1
        else:
            stats["paras_missing"] += 1

        # 脚注定位：用 80 字符初始指纹（比段落的 60 更长，因脚注常以通用引用格式
        # 开头如 "European Union's appellant's submission, para. XX"，短指纹会在
        # 多页命中），并用父段落页码 para_page_hint 就近消歧——脚注通常在父段落
        # 同页或附近 1-2 页。
        for fn in rec.get("footnotes") or []:
            stats["fns"] += 1
            fn_text = (fn.get("text") or "").strip()
            fn_id = fn.get("fn_id", "")
            if fn_text:
                fn_page = search_page(norm_pages, fn_text, body_start,
                                      snippet_len=80, min_length=15,
                                      para_page_hint=page_start)
            else:
                fn_page = 0
            fn_printed = printed_pages[fn_page - 1] if fn_page else ""
            fn_rows.append({
                "doc_id": doc_id, "para_id": para_id, "fn_id": fn_id,
                "page_pdf": fn_page, "page_printed": fn_printed,
            })
            if fn_page:
                stats["fns_found"] += 1
            else:
                stats["fns_missing"] += 1

    doc.close()
    return para_rows, fn_rows, stats


def main() -> int:
    # 按 doc_id 分组读取 parsed_v1.jsonl
    v1_by_doc: dict[str, list[dict]] = {}
    with open(PARSED, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            v1_by_doc.setdefault(r["doc_id"], []).append(r)

    manifest = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))
                if r["included"] == "true"]

    OUT_PARA.parent.mkdir(parents=True, exist_ok=True)
    OUT_FN.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    all_para_rows: list[dict] = []
    all_fn_rows: list[dict] = []
    doc_stats: dict[str, dict] = {}

    for row in manifest:
        doc_id = row["doc_id"]
        pdf = str(RAW / f"{doc_id}.pdf")
        v1_paras = v1_by_doc.get(doc_id, [])
        if not v1_paras:
            print(f"[SKIP] {doc_id} (parsed_v1 无段落)")
            continue

        para_rows, fn_rows, stats = map_doc(pdf, doc_id, row["doc_type"], v1_paras)
        all_para_rows.extend(para_rows)
        all_fn_rows.extend(fn_rows)
        doc_stats[doc_id] = stats

        p_rate = stats["paras_found"] / stats["paras"] if stats["paras"] else 0
        f_rate = stats["fns_found"] / stats["fns"] if stats["fns"] else 0
        flag = " OK" if stats["paras_missing"] == 0 and stats["fns_missing"] == 0 else ""
        print(f"{doc_id}: paras={stats['paras']} found={stats['paras_found']} "
              f"({p_rate:.1%}) missing={stats['paras_missing']} | "
              f"fns={stats['fns']} found={stats['fns_found']} ({f_rate:.1%}){flag}")

    # 写段落页映射
    with open(OUT_PARA, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "para_id", "order_in_doc",
                                          "page_pdf_start", "page_pdf_end",
                                          "page_printed_start", "page_printed_end"])
        w.writeheader()
        w.writerows(all_para_rows)

    # 写脚注页映射
    with open(OUT_FN, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "para_id", "fn_id",
                                          "page_pdf", "page_printed"])
        w.writeheader()
        w.writerows(all_fn_rows)

    # 汇总
    total_paras = sum(s["paras"] for s in doc_stats.values())
    total_found = sum(s["paras_found"] for s in doc_stats.values())
    total_missing = sum(s["paras_missing"] for s in doc_stats.values())
    total_fns = sum(s["fns"] for s in doc_stats.values())
    total_fns_found = sum(s["fns_found"] for s in doc_stats.values())
    total_fns_missing = sum(s["fns_missing"] for s in doc_stats.values())
    fn_with_printed = sum(1 for r in all_fn_rows if r["page_printed"])

    summary = {
        "docs": doc_stats,
        "total_paras": total_paras,
        "total_paras_found": total_found,
        "total_paras_missing": total_missing,
        "total_fns": total_fns,
        "total_fns_found": total_fns_found,
        "total_fns_missing": total_fns_missing,
        "fn_with_printed_page": fn_with_printed,
        "para_map_rows": len(all_para_rows),
        "fn_map_rows": len(all_fn_rows),
        "output_para_map": str(OUT_PARA.relative_to(ROOT)),
        "output_fn_map": str(OUT_FN.relative_to(ROOT)),
    }
    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    p_rate = total_found / total_paras if total_paras else 0
    f_rate = total_fns_found / total_fns if total_fns else 0
    print(f"\n段落页映射 {len(all_para_rows)} 条 -> {OUT_PARA.relative_to(ROOT)}")
    print(f"脚注页映射 {len(all_fn_rows)} 条 -> {OUT_FN.relative_to(ROOT)}")
    print(f"段落定位率: {total_found}/{total_paras} ({p_rate:.1%}), missing={total_missing}")
    print(f"脚注定位率: {total_fns_found}/{total_fns} ({f_rate:.1%}), missing={total_fns_missing}")
    print(f"印刷页号覆盖: {fn_with_printed}/{len(all_fn_rows)}")
    if total_missing:
        print(f"⚠ {total_missing} 个段落未定位（snippet 太短或跨页断裂），页码为 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
