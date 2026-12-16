# -*- coding: utf-8 -*-
"""A任务1 步骤3：从 parsed_v1.jsonl 抽取引用锚点 -> data/anchors/anchors_v1.csv。

匹配来源（全部基于真实文本）：
  1. 文号形式：WT/DS344/R、WT/DS344/AB/R、WT/DS344/RW（含 DS 号与报告类型）；
  2. 裸 DS 号：DS344、DS 344；
  3. 案件别名：case_dictionary.csv 的 case_short + aliases（短标题/全称/文号），
     大小写不敏感、词边界约束，原样保留 en dash/ASCII dash 两种写法。
规范化：调用 B 交付的 code/normalize/case_lookup.py（明确 DS 号 > 精确别名 >
包含匹配 > 0.85 模糊），歧义短标题仅在引用方协定领域能唯一消歧时返回，
否则 cited_case_id/cited_case_short 留空（表 1 约定）。
同段同被引案合并为一条锚点（优先带文号的匹配，取最长片段）；
cited_paragraph 从锚点前后窗口取 "para. 6.12 / paras. 7.1-7.5" 形式；
cited_report_type 优先取文号，其次取窗口内 "Panel Report /
Appellate Body Report" 表述；
trigger_word 取锚点前最近触发词（see / as found in 等）；
脚注文本同样抽取，in_footnote=true（B 特征设计 4.1 建议新增列，待组内确认）。

用法：python src/extract/extract_anchors.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARSED = ROOT / "data" / "parsed" / "parsed_v1.jsonl"
MANIFEST = ROOT / "data" / "manifest.csv"
OUT = ROOT / "data" / "anchors" / "anchors_v1.csv"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "parse"))
from normalize.case_lookup import CaseLookup, normalize_key  # noqa: E402

SYMBOL_RE = re.compile(r"WT/DS\s?(\d{1,3})(?:/(AB))?/R\s?(W)?", re.IGNORECASE)
BARE_DS_RE = re.compile(r"(?<![A-Za-z0-9/])DS\s?(\d{1,3})(?!\d)", re.IGNORECASE)
PARA_REF_RE = re.compile(
    r"(?:para(?:graph)?s?\.?\s*)(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?", re.IGNORECASE)
TRIGGER_RE = re.compile(
    r"(see\s+also|see\s+supra|see,?\s+e\.?g\.?|see|as\s+(?:found|stated|noted|set\s+out|"
    r"explained|recalled)\s+in|(?:cited|quoted|referred\s+to)\s+in|e\.?g\.)",
    re.IGNORECASE)
PANEL_CUE = re.compile(r"\bPanel\s+Report\b", re.IGNORECASE)
AB_CUE = re.compile(r"\bAppellate\s+Body\s+Report\b|\bAB\s+Report\b", re.IGNORECASE)
SAME_DISPUTE_RE = re.compile(r"\bthe\s+(?:Panel|Appellate\s+Body)'?s?\s+Report\b")

MIN_ALIAS_LEN = 8

# 成员国简称 -> 全称（WTO 文书里短标题两种写法都常见）
_MEMBER_FULL = [
    ("US", "United States"), ("EC", "European Communities"),
    ("EU", "European Union"), ("EEC", "European Economic Community"),
]
_PAREN_FULL = [("(Korea)", "(Korea, Republic of)"), ("(EC)", "(European Communities)"),
               ("(US)", "(United States)")]


def member_variants(alias: str) -> list[str]:
    """如 'EC – Bed Linen' -> ['EC – Bed Linen', 'European Communities – Bed Linen']"""
    out = [alias]
    for short, full in _MEMBER_FULL:
        if alias.startswith(short + " "):
            rest = alias[len(short):]
            if rest[:1] == " " and rest.lstrip()[:1] in ("–", "-"):
                out.append(full + rest)
    for short, full in _PAREN_FULL:
        if short in alias:
            out.append(alias.replace(short, full))
    return out


def dash_variants(alias: str) -> list[str]:
    """ASCII 连字符与 en dash 双向变体（报告原文两式并存）。"""
    out = [alias]
    for src, dst in ((" - ", " – "), (" – ", " - ")):
        if src in alias:
            out.append(alias.replace(src, dst))
    return out


_DASH_SPACE_RE = re.compile(r"\s*[–—−-]\s*")


def norm_dashes(s: str) -> str:
    """破折号归一化：'US – Line Pipe' / 'US –Line Pipe' / 'US-Line Pipe'
    -> 'US–Line Pipe'（消除排版空格差异）。"""
    return _DASH_SPACE_RE.sub("–", s)


def dash_norm_variants(alias: str) -> list[str]:
    """用于匹配归一化文本的别名形式。"""
    return [norm_dashes(a) for a in dash_variants(alias)]


def build_alias_re(lookup: CaseLookup, extra_aliases: list[str] | None = None) -> re.Pattern:
    """case_short + aliases（含成员国全称变体）+ 各报告 CASES CITED 收割的短标题
    组成单一大交替（无捕获组），匹配后经 normalize_key 反查候选 DS。"""
    parts: list[str] = []
    seen = set()
    with open(ROOT / "data" / "lexicon" / "case_dictionary.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for alias in [row["case_short"], *row["aliases"].split("|")]:
                for variant in member_variants(alias.strip()):
                    dv = norm_dashes(variant)
                    if len(dv) < MIN_ALIAS_LEN:
                        continue
                    if re.fullmatch(r"DS\s?\d{1,3}", dv, re.IGNORECASE):
                        continue  # 裸 DS 号由 BARE_DS_RE 覆盖
                    key = dv.lower()
                    if key not in seen:
                        seen.add(key)
                        parts.append(re.escape(dv))
    for alias in extra_aliases or []:
        for variant in member_variants(alias.strip()):
            dv = norm_dashes(variant)
            if len(dv) < MIN_ALIAS_LEN:
                continue
            key = dv.lower()
            if key not in seen:
                seen.add(key)
                parts.append(re.escape(dv))
    parts.sort(key=len, reverse=True)
    boundary = r"(?<![\w–—’])(?:{0})(?![\w–—’])"
    return re.compile(boundary.format("|".join(parts)), re.IGNORECASE)


def report_type_of(symbol_match: re.Match | None, win: str) -> str:
    if symbol_match and symbol_match.group(2):
        return "AB"
    if symbol_match:
        return "PANEL"  # WT/DSxx/R 与 /RW 均为专家组报告
    if AB_CUE.search(win):
        return "AB"
    if PANEL_CUE.search(win):
        return "PANEL"
    return ""


def extract_para_ref(win: str) -> str:
    m = PARA_REF_RE.search(win)
    if not m:
        return ""
    if m.group(2):
        return f"{m.group(1)}-{m.group(2)}"
    return m.group(1)


def extract_trigger(before: str) -> str:
    ms = list(TRIGGER_RE.finditer(before))
    return ms[-1].group(1).lower() if ms else ""


def resolve_variant(lookup: CaseLookup, raw: str, context: dict | None) -> tuple[str, str]:
    """先直接解析；失败时把成员国全称变体折回简称再试（如
    'European Communities – Bed Linen' -> 'EC – Bed Linen'）。"""
    r = lookup.resolve(raw, context)
    if r[0]:
        return r
    for short, full in _MEMBER_FULL:
        if raw.startswith(full + " "):
            rest = raw[len(full):]
            if rest[:1] == " " and rest.lstrip()[:1] in ("–", "-"):
                r2 = lookup.resolve(short + rest, context)
                if r2[0]:
                    return r2
    for short, full in _PAREN_FULL:
        if full in raw:
            r2 = lookup.resolve(raw.replace(full, short), context)
            if r2[0]:
                return r2
    return r


def harvest_case_titles(pdf_path: Path, body_start: int) -> set[str]:
    """从封面后、正文前的 'CASES CITED' 表收割斜体短标题行（真实数据，
    含词典没有的 GATT 时代报告），供本报告文本匹配。"""
    import fitz
    titles: set[str] = set()
    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return titles
    for pno in range(1, max(1, body_start)):
        for b in doc[pno].get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for l in b["lines"]:
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                txt = "".join(s["text"] for s in spans).strip()
                if not (8 <= len(txt) <= 80):
                    continue
                if txt.endswith(",") or "...." in txt:
                    continue
                if "–" not in txt and " - " not in txt:
                    continue
                if any(s["flags"] & 2 for s in spans):  # 斜体 = 短标题
                    titles.add(txt)
    return titles


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """破折号归一化文本 + 归一化位置->原始位置映射（用于还原 char_start/end）。"""
    out: list[str] = []
    fwd: list[int] = []  # fwd[i] = 归一化文本第 i 个字符在原文中的下标
    i = 0
    n = len(text)
    while i < n:
        m = _DASH_SPACE_RE.match(text, i)
        if m:
            out.append("–")
            fwd.append(i)
            i = m.end()
        else:
            out.append(text[i])
            fwd.append(i)
            i += 1
    return "".join(out), fwd


def extract_from_text(text: str, ctx: dict, doc_meta: dict,
                      lookup: CaseLookup, alias_re: re.Pattern) -> list[dict]:
    """text 内抽取锚点；ctx 为段落元信息。匹配在破折号归一化文本上进行，
    char_start/char_end 还原为原文偏移。"""
    ntext, fwd = _norm_with_map(text)

    def to_orig(p: int) -> int:
        if p <= 0:
            return 0
        if p >= len(fwd):
            return len(text)
        return fwd[p]

    def to_orig_end(p: int) -> int:
        if p <= 0:
            return 0
        if p > len(fwd):
            return len(text)
        return fwd[p - 1] + 1

    matches: list[dict] = []
    # 1) 文号 + 裸 DS 号
    for m in SYMBOL_RE.finditer(ntext):
        matches.append({"start": m.start(), "end": m.end(), "span": m.group(0),
                        "ds": f"DS{int(m.group(1))}", "type": report_type_of(m, ""),
                        "raw": m.group(0), "kind": "symbol"})
    for m in BARE_DS_RE.finditer(ntext):
        if any(prev["start"] <= m.start() < prev["end"] for prev in matches):
            continue  # 已被文号覆盖
        matches.append({"start": m.start(), "end": m.end(), "span": m.group(0),
                        "ds": f"DS{int(m.group(1))}", "type": "", "raw": m.group(0),
                        "kind": "ds"})
    # 2) 案件别名（含全称变体与各报告收割的 GATT 时代短标题）
    for m in alias_re.finditer(ntext):
        matches.append({"start": m.start(), "end": m.end(), "span": m.group(0),
                        "ds": "", "type": "", "raw": m.group(0), "kind": "alias"})
    # 3) 同案报告指称：无案件名限定的 "the Panel Report" / "the Appellate
    #    Body Report"（±100 字符内无别名/DS 号时视为引用本案报告，预实验口径）
    if doc_meta.get("ds_number"):
        for m in SAME_DISPUTE_RE.finditer(ntext):
            if any(abs(m.start() - x["start"]) < 100 or abs(m.start() - x["end"]) < 100
                   for x in matches):
                continue
            rtype = "AB" if "Appellate" in m.group(0) else "PANEL"
            matches.append({"start": m.start(), "end": m.end(), "span": m.group(0),
                            "ds": doc_meta["ds_number"], "type": rtype,
                            "raw": m.group(0), "kind": "same"})

    # 3) 合并重叠 + 同段同案去重
    matches.sort(key=lambda x: (x["start"], -x["end"], x["kind"] == "symbol"))
    anchors: list[dict] = []
    kept_pos: list[tuple[int, int]] = []
    used_cases: set[str] = set()
    for m in matches:
        if any(s <= m["start"] < e for s, e in kept_pos):
            continue
        if m["kind"] == "same":
            case_id, short = m["ds"], lookup.id_to_short.get(m["ds"], "")
        else:
            case_id, short = resolve_variant(
                lookup, m["raw"], context={"agreement_area": doc_meta["agreement_area"]})
        if not case_id and m.get("cand"):
            # 别名匹配未解析（歧义）——保持未解析，不猜
            case_id, short = "", ""
        if case_id in used_cases:
            continue
        used_cases.add(case_id or m["raw"])
        s0, e0 = to_orig(m["start"]), to_orig_end(m["end"])
        win_before = text[max(0, s0 - 140):s0]
        win_after = text[e0:e0 + 120]
        rtype = m["type"] or report_type_of(None, win_before)
        kept_pos.append((m["start"], m["end"]))
        anchors.append({
            "char_start": s0, "char_end": e0,
            "citation_span": text[s0:e0],
            "trigger_word": extract_trigger(win_before),
            "cited_raw": text[s0:e0], "cited_case_id": case_id,
            "cited_case_short": short, "cited_report_type": rtype,
            "cited_paragraph": extract_para_ref(
                win_before + " " + text[s0:e0] + " " + win_after),
        })
    return anchors


def main() -> int:
    lookup = CaseLookup.load()
    meta = {r["doc_id"]: r for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))
            if r["included"] == "true"}
    # 各报告 CASES CITED 收割短标题（含词典外的 GATT 时代报告）
    extra: set[str] = set()
    try:
        from parse_reports import body_start_page
        import fitz
        for did in meta:
            pdf = ROOT / "data" / "raw" / f"{did}.pdf"
            if pdf.exists():
                doc = fitz.open(str(pdf))
                extra |= harvest_case_titles(pdf, body_start_page(doc))
        print(f"CASES CITED 收割短标题 {len(extra)} 条")
    except Exception as e:
        print(f"[WARN] 收割短标题失败: {e}")
    alias_re = build_alias_re(lookup, sorted(extra))

    fieldnames = ["anchor_id", "doc_id", "para_id", "char_start", "char_end",
                  "citation_span", "trigger_word", "cited_raw", "cited_case_id",
                  "cited_case_short", "cited_report_type", "cited_paragraph",
                  "section", "agreement_area", "complainant", "respondent",
                  "report_year", "dedup_keep", "in_footnote"]
    rows: list[dict] = []
    stats: dict[str, int] = {}
    with open(PARSED, encoding="utf-8") as f:
        for line in f:
            para = json.loads(line)
            did = para["doc_id"]
            dm = meta.get(did)
            if dm is None:
                continue
            ctx = {"doc_id": did, "para_id": para["para_id"],
                   "section": para["section"], "agreement_area": dm["agreement_area"]}
            seq = 0
            for in_fn, text in [(False, para["text"]),
                                *[(True, fn["text"]) for fn in para["footnotes"] if fn["text"].strip()]]:
                for a in extract_from_text(text, ctx, dm, lookup, alias_re):
                    seq += 1
                    a.update({
                        "anchor_id": f"{did}#{para['para_id']}#{seq:02d}",
                        "doc_id": did, "para_id": para["para_id"],
                        "section": para["section"],
                        "agreement_area": dm["agreement_area"],
                        "complainant": dm["complainant"],
                        "respondent": dm["respondent"],
                        "report_year": int(dm["report_year"]),
                        "dedup_keep": "false", "in_footnote": "true" if in_fn else "false",
                    })
                    rows.append(a)
                    stats[did] = stats.get(did, 0) + 1

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    for did in sorted(stats):
        print(f"{did}: {stats[did]} anchors")
    print(f"\nanchors_v1.csv 共 {len(rows)} 行 -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
