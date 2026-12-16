# -*- coding: utf-8 -*-
"""anchors_v3：在 extract_anchors.py 之上打两个补丁，重跑出修复版锚点表。

补丁 1（U+2012 漏引）：把 _DASH_SPACE_RE 的字符类从 [–—−-] 扩到
    [\u2010-\u2015\u002D\u2212]
覆盖 U+2010（hyphen）、U+2011（non-breaking hyphen）、U+2012（figure dash）、
U+2013（en dash）、U+2014（em dash）、U+2015（horizontal bar）。
修完后源文 'US ‒ Corrosion-Resistant Steel'（U+2012）归一化为 'US–Corrosion...'
与别名一致，匹配恢复。现有锚点的 char_start/char_end 不变（单字符→单字符，映射长度不变）。

补丁 2（Period of Review 误引）：harvest_case_titles 收割 CASES CITED 表时，
过滤含 'Period of Review' / 'Review Period' / 'Investigation Period' 的行，
以及带括号日期范围的行（如 '...(2 August 2001 – 28 February'）。
这些不是 WTO 案名，是 DOC 复审期表述。

输出：data/anchors/anchors_v3_raw.csv（19 列，与 v1 同 schema）。
之后由 backfill_footnote_index_v1.py --input ... --output ... 补脚注归属列。

用法：
  .venv/Scripts/python.exe src/extract/extract_anchors_v3.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "extract"))

import extract_anchors as ea  # noqa: E402

# --- 补丁 1：扩破折号字符类 -------------------------------------------------
EA_DASH_CLASS = r"[\u2010-\u2015\u002D\u2212]"          # hyphen..horizontal bar + ASCII + minus
ea._DASH_SPACE_RE = re.compile(rf"\s*{EA_DASH_CLASS}\s*")

# --- 补丁 2：过滤 Period of Review 等非案名行 -------------------------------
_REVIEW_PERIOD_RE = re.compile(
    r"Period\s+of\s+Review|Review\s+Period|Investigation\s+Period|Sunset\s+Review",
    re.IGNORECASE)
_PAREN_DATE_RE = re.compile(r"\([^)]*\d{4}[^)]*\)")     # 括号内含年份

_orig_harvest = ea.harvest_case_titles


def harvest_case_titles_v3(pdf_path: Path, body_start: int) -> set[str]:
    titles = _orig_harvest(pdf_path, body_start)
    filtered = set()
    for t in titles:
        if _REVIEW_PERIOD_RE.search(t):
            continue
        if _PAREN_DATE_RE.search(t):
            continue
        filtered.add(t)
    return filtered


ea.harvest_case_titles = harvest_case_titles_v3

# --- 输出路径 ---------------------------------------------------------------
OUT = ROOT / "data" / "anchors" / "anchors_v3_raw.csv"
ea.OUT = OUT


def main() -> int:
    print(f"[v3] dash class = {EA_DASH_CLASS}")
    print(f"[v3] harvest filter = Period of Review / paren-date excluded")
    print(f"[v3] output = {OUT}")
    return ea.main()


if __name__ == "__main__":
    sys.exit(main())
