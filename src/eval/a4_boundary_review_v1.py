"""A4: rule-extraction boundary review (no BIO model, no invented extraction F1).

Purpose
-------
The anchor table `data/anchors/anchors_v1.csv` is produced by a rule extractor.
What can be verified is not "extraction quality" in the modelling sense, but:

  1. whether every anchor's character offsets reproducibly return its own
     citation_span on the correct base text (paragraph vs footnote block);
  2. whether the returned span is the right *boundary* (complete case title,
     no citation formula attached, not a fragment, not a bare parenthetical);
  3. how often a footnote anchor cannot be pinned to one footnote block with
     the fields stored in the anchor table (this matters for Web evidence links
     and PDF highlighting).

This script re-derives the evidence for the 30-row review worksheet, attaches
the reviewer's verdicts (authored by the project lead on 2026-12-07), and scans
the full anchor population for mechanically detectable boundary defects.

Outputs (results/tables/week4_boundary_review_2026-12-07/):
  A4_boundary_review_sample30_reviewed.csv  30 rows, evidence + verdict
  A4b_span_defects_population.csv           per-anchor flags for all 3,155
  A1b_footnote_locator_ambiguity.csv        footnote anchors x candidate blocks
  A4_boundary_review_summary.json           counts, shares, Wilson intervals

Run:  .venv/Scripts/python.exe src/eval/a4_boundary_review_v1.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANCHORS = ROOT / "data/anchors/anchors_v1.csv"
PARSED = ROOT / "data/parsed/parsed_v1.jsonl"
META = ROOT / "data/lexicon/case_metadata.csv"
WORKSHEET = (ROOT / "results/tables/week4_backend_audit_2026-12-07"
             / "A4_boundary_review_sample30.csv")
OUT = ROOT / "results/tables/week4_boundary_review_2026-12-07"
REVIEW_DATE = "2026-12-07"
REVIEWER = "项目负责人（本轮代行复核，单人判定）"

# --------------------------------------------------------------------------
# Reviewer verdicts. One primary verdict per row; secondary issues go in the
# note. Vocabulary is deliberately small so shares are interpretable.
#   ok                  boundary complete and points to one identifiable case
#   ok_alias_duplicate   boundary complete, but same case as an adjacent anchor
#   truncated_tail       span stops inside the title
#   truncated_head       span starts inside the title (e.g. only the parenthetical)
#   over_wide            span swallows the citation formula ("Report, ...")
#   formula_only         span is not a case name at all
#   false_positive       span is not a WTO dispute document
#   missed_sibling       another case cited in the same unit has no anchor
# --------------------------------------------------------------------------
VERDICTS: dict[str, tuple[str, str]] = {
    "DS468_PANEL_2015#7.533#01": ("ok", "正文；'US – Wheat Gluten' 后接 ' that: Article 12.3 states'，片段前为 'observed in '。完整短名，边界正确；DS166 已解析。"),
    "DS464_PANEL_2016#7r49-7.50#01": ("ok", "正文；'We agree with the US – Upland Cotton panel that certain factual circumstances'，前后无多余成分。DS267 已解析。"),
    "DS336_PANEL_2007#VIIr92-2.1#02": ("ok", "正文；'In Mexico – Anti-Dumping Measures on Rice, the Appellate Body 573 ...'，片段止于案名，未吞入逗号或脚注号。DS295。"),
    "DS344_AB_2008#111#02": ("ok", "正文；同句先 'US – Zeroing (EC)'（另锚点）后 'under US – Zeroing (Japan), \"the amount...'。两案各自独立成锚，边界正确。"),
    "DS397_AB_2011#IIr1-52#01": ("ok", "正文；'For example, in Guatemala – Cement II, the panel found...'。完整短名，DS156。"),
    "DS336_PANEL_2007#4.99#01": ("ok", "正文；'similar to that in Thailand – H- Beams, where the Panel found'。原文该处写作 'H- Beams'（连字符后有空格），是源文本排版而非边界错误；DS122 仍解析成功。"),
    "DS350_PANEL_2009#VIIr97-37#10": ("ok", "正文；'Subsequently, in US – Oil Country Tubular Goods Sunset Reviews, the Appellate Body went further'。完整短名，DS268。"),
    "DS471_PANEL_2017#7r448-7.448#01": ("ok", "正文括号引用链 '(Appellate Body Report, US – Corrosion-Resistant Steel Sunset Review, fn 64; and Panel Reports, US – Export Restraints, para. 2.4; and US – Upland Cotton, fn 701)'；同链另两案各有独立锚点（3381-3403、3420-3438），本锚点未越界吞入 'fn 64'。"),
    "DS437_AB_2015#2.163#01": ("ok", "正文；'In US – Anti-Dumping and Countervailing Duties (China), the Appellate Body emphasized'。含括号限定 (China)，属标题的一部分；DS379。"),
    "DS437_AB_2015#2.72#01": ("ok", "正文；'findings in US – Anti-Dumping and Countervailing Duties (China) are not \"persuasive\"'。边界止于右括号，未吞入 ' are not'。"),
    "DS449_PANEL_2014#7r219-7.213#01": ("ok", "正文；'agree with the panel in EC – IT Products which interpreted'。边界正确。cited_case_id 留空非缺陷：该短名对应 DS375/376/377 三个争端组，按锚点表约定歧义时不指派单一 ID。"),
    "DS344_PANEL_2008#7.57#01": ("ok", "正文；'particularly in US – Softwood Lumber V.'，片段后仅句点。DS264。"),
    "DS350_PANEL_2009#6.12#02": ("false_positive", "尾部截断且非 WTO 文书：片段 'Stainless Steel Bar From Germany (Period of Review:  2 August 2001 – 28 February' 停在美国商务部复审期中间（后文为 ' 2003), Stainless Steel Bar From Italy...'）。这是美国国内行政复审名称，属误引；同时括号未闭合，cited_case_id 为空。同一段落 3 个锚点均有同样的截断，说明是正则对 'Period of Review' 结构的系统性失配。"),
    "DS437_AB_2015#2.103#01": ("ok", "正文；'Referring to the Appellate Body report in US – Countervailing Duty Investigation on DRAMS, the United States submits'。完整短名，DS296。"),
    "DS121_AB_2000#37#02": ("ok_alias_duplicate", "正文；原文为 'Korea – Taxes on Alcoholic Beverages (\"Korea – Alcoholic Beverages\")'。全称与括号别名各成一个锚点（148-184、187-214），指向同一案。边界本身正确，但去重口径必须按案合并，否则该处会被计为两次引用。"),
    "DS471_AB_2017#5r59-5.59#03": ("ok", "脚注[0]；'Appellate Body Report, US – Washing Machines, para. 5.63.'。片段前后为 'Report, ' 与 ', para.'，边界正确；同段另有正文锚点与重复脚注锚点，属去重范畴。"),
    "DS471_AB_2017#5r130-5.131#01": ("missed_sibling", "脚注[2]；本锚点 'US – Oil Country Tubular Goods Sunset Reviews' 正确，但同一脚注后半句 'US ‒ Corrosion-Resistant Steel Sunset Review, para. 82.' 中的第二案未被抽取（该脚注在本段只有 1 个锚点）。原因是该处用的是 U+2012 FIGURE DASH '‒' 而非 U+2013 EN DASH，别名变体表未覆盖此字符。"),
    "DS464_PANEL_2016#7r9-7.9#01": ("ok", "脚注[0]；'See Appellate Body Reports, US – Softwood Lumber V (Article 21.5 – Canada), paras. 86 and 97; and US – Zeroing (Japan), para. 131.'。本锚点含 (Article 21.5 – Canada) 限定语，属标题一部分；后一案另有锚点。边界正确。"),
    "DS471_PANEL_2017#7r181-7.178#04": ("ok", "脚注[2]；'see also Appellate Body Report, US – Softwood Lumber V (Article 21.5 – Canada),fn 166.'。边界正确，未吞入 ',fn 166'（原文此处缺空格，属源文本排版）。"),
    "DS471_AB_2017#5r55-5.55#04": ("ok", "脚注[1]；'Appellate Body Report, US – Washing Machines, para. 5.63.'。边界正确。"),
    "DS437_AB_2015#4r2-4.188#01": ("ok", "脚注[0]；'Appellate Body Report, US – Softwood Lumber VI (Article 21.5 – Canada), para. 93.'。完整含 21.5 限定，DS277。"),
    "DS471_PANEL_2017#7r114-7.111#02": ("ok", "脚注[0]；\"See, e.g. China's first written submission, fn 211 (referring to Panel Report, US – Upland Cotton, para. 7.1329).\"。触发词 'see, e.g.' 在锚点之外，片段只含案名，边界正确。"),
    "DS523_PANEL_2018#7r1-7.128#03": ("ok", "脚注[0]；引用链 '... (referring to Appellate Body Reports, US – 1916 Act, fn 59; US – Corrosion-Resistant Steel Sunset Review, para. 100; ...)'。本锚点边界正确；同链其余三案各有锚点（123-167、184-201、232-258）。cited_case_id 留空属歧义约定（DS136/DS162）。"),
    "DS437_AB_2015#4.3#26": ("ok", "脚注[5]；极长引用链中 'US – Zeroing (Japan) (Article 21.5 – Japan), para. 108.'，边界正确。注意该段 28 个锚点共用少量偏移区间，脚注块归属需靠额外索引才能唯一确定（见 A1b）。"),
    "DS523_PANEL_2018#7r1-7.118#06": ("ok", "脚注[1]；'(referring to Appellate Body Reports, US – Oil Country Tubular Goods Sunset Reviews, paras. 172 and 187; and US – Corrosion-Resistant Steel Sunset Review, para. 82)'。本锚点边界正确，前一案另有锚点。"),
    "DS471_PANEL_2017#7r457-7.457#03": ("ok", "脚注[0]；'See also Appellate Body Report, EC – Poultry, para. 113; and Panel Reports, EC – Poultry, para. 7.65; and EC – IT Products, para. 7.159.'。本锚点取首次出现处，同脚注内 'EC – IT Products' 另有锚点；重复出现的同一案不再成锚属去重设计。"),
    "DS471_PANEL_2017#7r258-7.256#02": ("ok", "脚注[0]；'Panel Report, US – Zeroing (Japan) (Article 21.5 – Japan), para. 7.105.'。边界正确。"),
    "DS468_PANEL_2015#7.141#10": ("ok", "脚注[2]；'Panel Reports, US – Steel Safeguards, para. 10.168; Appellate Body Report, US – Steel Safeguards, paras. 358–361.'。本锚点对应第二次出现（较长的 AB 引证），边界正确；第一次出现另有锚点。"),
    "DS471_AB_2017#5r18-5.18#01": ("truncated_head", "头部截断兼漏引：脚注[0] 原文 'Appellate Body Report, EC – Fasteners (Article 21.5 – China), para. 5.46'，锚点只取括号限定语 '(Article 21.5 – China)'，案名 'EC – Fasteners' 本身没有任何锚点（本段 6 个锚点为该括号 x2、China – GOES x2、Large Civil Aircraft x2）。后果是该脚注引用的主要案件在数据里不可见，且括号片段被当成案名参与统计。"),
    "DS468_PANEL_2015#7.298#06": ("ok", "脚注[3]；'Panel Report, Argentina – Footwear (EC), para. 8.250; Panel Report, US – Wheat Gluten, para. 8.108.'。本锚点边界正确，前一案另有锚点。"),
}

SETTINGS = {
    "DS468_PANEL_2015#7.533#01": "正文",
    "DS464_PANEL_2016#7r49-7.50#01": "正文",
    "DS336_PANEL_2007#VIIr92-2.1#02": "正文引用",
    "DS344_AB_2008#111#02": "正文引用",
    "DS397_AB_2011#IIr1-52#01": "正文引用",
    "DS336_PANEL_2007#4.99#01": "正文引用",
    "DS350_PANEL_2009#VIIr97-37#10": "正文引用",
    "DS471_PANEL_2017#7r448-7.448#01": "正文括号引证链",
    "DS437_AB_2015#2.163#01": "正文引用",
    "DS437_AB_2015#2.72#01": "正文引用",
    "DS449_PANEL_2014#7r219-7.213#01": "正文引用",
    "DS344_PANEL_2008#7.57#01": "正文引用",
    "DS350_PANEL_2009#6.12#02": "正文列举（美国国内复审）",
    "DS437_AB_2015#2.103#01": "正文引用",
    "DS121_AB_2000#37#02": "正文全称+括号别名",
    "DS471_AB_2017#5r59-5.59#03": "脚注引证",
    "DS471_AB_2017#5r130-5.131#01": "脚注引证链",
    "DS464_PANEL_2016#7r9-7.9#01": "脚注引证链",
    "DS471_PANEL_2017#7r181-7.178#04": "脚注引证链",
    "DS471_AB_2017#5r55-5.55#04": "脚注引证",
    "DS437_AB_2015#4r2-4.188#01": "脚注引证",
    "DS471_PANEL_2017#7r114-7.111#02": "脚注转引",
    "DS523_PANEL_2018#7r1-7.128#03": "脚注引证链",
    "DS437_AB_2015#4.3#26": "脚注长引证链",
    "DS523_PANEL_2018#7r1-7.118#06": "脚注引证链",
    "DS471_PANEL_2017#7r457-7.457#03": "脚注引证链",
    "DS471_PANEL_2017#7r258-7.256#02": "脚注引证",
    "DS468_PANEL_2015#7.141#10": "脚注引证链",
    "DS471_AB_2017#5r18-5.18#01": "脚注限定语",
    "DS468_PANEL_2015#7.298#06": "脚注引证链",
}

DANGLING = re.compile(r"\b(on|of|and|for|the|to|in|by|from)\s*$", re.I)
FORMULA = re.compile(r"\bReport\s*,", re.I)
MEMBER = (r"(?:US|EC|EU|Korea|Japan|China|Canada|Brazil|Australia|Mexico|Thailand|India|"
          r"Argentina|Turkey|Indonesia|Guatemala|Chile|Colombia|Peru|Philippines|Russia|"
          r"Ukraine|Norway|Egypt|Honduras|Pakistan)")
FIGURE_DASH_RE = re.compile(rf"\b({MEMBER})\s*\u2012\s")


def is_true(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_parsed() -> dict[tuple[str, str], dict]:
    out = {}
    with PARSED.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[(rec["doc_id"], str(rec["para_id"]))] = rec
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def base_text(rec: dict | None, row) -> tuple[str | None, str, int | None]:
    """Return (text, kind, footnote_index) using the in_footnote-dependent basis."""
    if rec is None:
        return None, "missing", None
    span = str(row.citation_span)
    cs, ce = int(row.char_start), int(row.char_end)
    if not is_true(row.in_footnote):
        return rec.get("text") or "", "paragraph", None
    for i, fn in enumerate(rec.get("footnotes") or []):
        text = fn.get("text") or ""
        if 0 <= cs <= ce <= len(text) and text[cs:ce] == span:
            return text, f"footnote[{i}]", i
    for i, fn in enumerate(rec.get("footnotes") or []):
        if span and span in (fn.get("text") or ""):
            return fn.get("text") or "", f"footnote[{i}](content)", i
    return None, "footnote_missing", None


def mechanical_flags(span: str, canonical: str | None) -> list[str]:
    """Diagnostic flags. Only the DEFECT set counts as a boundary defect in the summary."""
    flags = []
    if FORMULA.search(span):
        flags.append("over_wide_formula")
    if span.lower().startswith("the "):
        flags.append("over_wide_the")
    if span.startswith("("):
        flags.append("headless_parenthetical")
    if span.count("(") != span.count(")"):
        flags.append("unbalanced_parens")
    if DANGLING.search(span):
        flags.append("dangling_tail")
    if 0 < len(span) < 12:
        flags.append("short_span")
    if canonical:
        norm = lambda x: re.sub(r"[\u2010-\u2015\-]", "-", re.sub(r"\s+", " ", str(x)).strip().lower())
        c, s = norm(canonical), norm(span)
        if c and s and c != s and c.startswith(s) and len(s) >= 12:
            flags.append("strict_prefix_of_canonical")
        if c and s and c != s and s.endswith(c):
            flags.append("suffix_of_canonical")
    return flags


# Flags that constitute a boundary defect. `short_span` is excluded because
# WT/DS document symbols and short official titles are legitimate spans;
# `suffix_of_canonical` is excluded because it duplicates `over_wide_formula`.
DEFECT_FLAGS = {
    "over_wide_formula": "over_wide",           # span swallows the citation formula
    "over_wide_the": "formula_only",            # e.g. "the Panel Report" (same-dispute reference)
    "headless_parenthetical": "headless",       # span starts inside a parenthetical
    "unbalanced_parens": "truncated",           # title cut inside "( ... )"
    "dangling_tail": "truncated",               # title cut after a function word
    "strict_prefix_of_canonical": "truncated",  # shorter alias of a longer canonical title
}


def defect_class(flags: list[str], span: str) -> str:
    classes = [DEFECT_FLAGS[f] for f in flags if f in DEFECT_FLAGS]
    if not classes:
        return "none"
    for preferred in ("headless", "over_wide", "formula_only", "truncated"):
        if preferred in classes:
            return preferred
    return classes[0]


def review_sample(parsed: dict, anchors: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    sheet = pd.read_csv(WORKSHEET, dtype={"para_id": str})
    short = dict(zip(meta.case_id, meta.case_short))
    rows = []
    for row in sheet.itertuples():
        text, kind, fn_index = base_text(parsed.get((row.doc_id, str(row.para_id))), row)
        span = str(row.citation_span)
        canonical = short.get(row.cited_case_id) if isinstance(row.cited_case_id, str) else None
        slice_precise = "" if text is None else text[int(row.char_start):int(row.char_end)]
        pre = "" if text is None else text[max(0, int(row.char_start) - 90):int(row.char_start)]
        post = "" if text is None else text[int(row.char_end):int(row.char_end) + 90]
        verdict, note = VERDICTS[row.anchor_id]
        rows.append({
            "anchor_id": row.anchor_id,
            "doc_id": row.doc_id,
            "para_id": row.para_id,
            "in_footnote": is_true(row.in_footnote),
            "citation_span": span,
            "span_len_chars": len(span),
            "cited_case_id": row.cited_case_id if isinstance(row.cited_case_id, str) else "",
            "canonical_short": canonical or "",
            "char_start": int(row.char_start),
            "char_end": int(row.char_end),
            "offset_base": kind,
            "offset_footnote_index": fn_index if fn_index is not None else "",
            "slice_equals_span": bool(slice_precise == span),
            "context_pre": pre,
            "context_post": post,
            "mechanical_flags": "|".join(mechanical_flags(span, canonical)),
            "citation_setting": SETTINGS[row.anchor_id],
            "review_verdict": verdict,
            "reviewer": REVIEWER,
            "review_date": REVIEW_DATE,
            "review_note": note,
        })
    return pd.DataFrame(rows)


def scan_population(anchors: pd.DataFrame, parsed: dict, meta: pd.DataFrame) -> pd.DataFrame:
    short = dict(zip(meta.case_id, meta.case_short))
    out = []
    for row in anchors.itertuples():
        span = str(row.citation_span)
        canonical = short.get(row.cited_case_id) if isinstance(row.cited_case_id, str) else None
        flags = mechanical_flags(span, canonical)
        out.append({
            "anchor_id": row.anchor_id,
            "doc_id": row.doc_id,
            "para_id": row.para_id,
            "in_footnote": is_true(row.in_footnote),
            "dedup_keep": is_true(row.dedup_keep),
            "span_len_chars": len(span),
            "flags": "|".join(flags),
            "n_flags": len(flags),
            "defect_class": defect_class(flags, span),
            "is_defect": defect_class(flags, span) != "none",
            "citation_span": span,
        })
    return pd.DataFrame(out)


def footnote_locator(anchors: pd.DataFrame, parsed: dict) -> pd.DataFrame:
    rows = []
    for row in anchors.itertuples():
        if not is_true(row.in_footnote):
            continue
        rec = parsed.get((row.doc_id, str(row.para_id)))
        if rec is None:
            rows.append({"anchor_id": row.anchor_id, "n_candidate_blocks": 0, "candidates": "",
                         "ambiguity": "no_paragraph"})
            continue
        span = str(row.citation_span)
        cs, ce = int(row.char_start), int(row.char_end)
        hits = [i for i, fn in enumerate(rec.get("footnotes") or [])
                if 0 <= cs <= ce <= len(fn.get("text") or "") and (fn.get("text") or "")[cs:ce] == span]
        ambiguity = "unique" if len(hits) == 1 else ("ambiguous" if len(hits) >= 2 else "unlocatable")
        rows.append({
            "anchor_id": row.anchor_id,
            "doc_id": row.doc_id,
            "para_id": row.para_id,
            "dedup_keep": is_true(row.dedup_keep),
            "n_footnotes_in_paragraph": len(rec.get("footnotes") or []),
            "n_candidate_blocks": len(hits),
            "candidates": ",".join(str(i) for i in hits),
            "ambiguity": ambiguity,
        })
    return pd.DataFrame(rows)


def dash_missed(anchors: pd.DataFrame, parsed: dict) -> tuple[int, int, list[dict]]:
    """Case mentions written with U+2012 that no anchor covers -> likely missed citations."""
    covered: dict[tuple[str, str, bool], list[tuple[int, int]]] = {}
    for row in anchors.itertuples():
        key = (row.doc_id, str(row.para_id), is_true(row.in_footnote))
        covered.setdefault(key, []).append((int(row.char_start), int(row.char_end)))
    total = uncovered = 0
    samples = []
    for (doc_id, para_id), rec in parsed.items():
        blocks = [(False, rec.get("text") or "")]
        blocks += [(True, fn.get("text") or "") for fn in (rec.get("footnotes") or [])]
        for is_fn, text in blocks:
            for m in FIGURE_DASH_RE.finditer(text):
                total += 1
                start = m.start()
                end = start + 120
                spans = covered.get((doc_id, para_id, is_fn), [])
                if not any(cs <= start < ce + 1 for cs, ce in spans):
                    uncovered += 1
                    if len(samples) < 12:
                        samples.append({"doc_id": doc_id, "para_id": para_id, "in_footnote": is_fn,
                                        "mention": text[start:end].split("\n")[0][:110]})
    return total, uncovered, samples


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parsed = load_parsed()
    anchors = pd.read_csv(ANCHORS, dtype={"para_id": str})
    meta = pd.read_csv(META)

    reviewed = review_sample(parsed, anchors, meta)
    reviewed.to_csv(OUT / "A4_boundary_review_sample30_reviewed.csv", index=False, encoding="utf-8")

    population = scan_population(anchors, parsed, meta)
    population.to_csv(OUT / "A4b_span_defects_population.csv", index=False, encoding="utf-8")

    locator = footnote_locator(anchors, parsed)
    locator.to_csv(OUT / "A1b_footnote_locator_ambiguity.csv", index=False, encoding="utf-8")

    total_mentions, uncovered, dash_samples = dash_missed(anchors, parsed)

    verdict_counts = reviewed["review_verdict"].value_counts().to_dict()
    usable = int(verdict_counts.get("ok", 0) + verdict_counts.get("ok_alias_duplicate", 0))
    n = len(reviewed)
    lo, hi = wilson(usable, n)
    dlo, dhi = wilson(n - usable, n)

    keep = population[population["dedup_keep"]]
    flagged_all = population[population["is_defect"]]
    flagged_keep = keep[keep["is_defect"]]

    loc_fn = locator[locator["ambiguity"] == "ambiguous"]
    loc_keep = locator[locator["dedup_keep"]]

    summary = {
        "review_date": REVIEW_DATE,
        "reviewer": REVIEWER,
        "sampling": "stratified by in_footnote (15 + 15), random_state 20261207, "
                    "drawn from the 3,155 anchors whose offsets reproduce exactly",
        "n_reviewed": n,
        "verdict_counts": {k: int(v) for k, v in verdict_counts.items()},
        "usable_boundary": usable,
        "usable_share": round(usable / n, 4),
        "usable_wilson95": [lo, hi],
        "defect_share": round((n - usable) / n, 4),
        "defect_wilson95": [dlo, dhi],
        "by_in_footnote": {
            str(flag): {
                "n": int(sub.shape[0]),
                "usable": int(sub["review_verdict"].isin(["ok", "ok_alias_duplicate"]).sum()),
                "defects": sub.loc[~sub["review_verdict"].isin(["ok", "ok_alias_duplicate"]),
                                   "review_verdict"].tolist(),
            }
            for flag, sub in reviewed.groupby("in_footnote")
        },
        "offset_basis": {
            "all_slices_equal_to_span": bool(reviewed["slice_equals_span"].all()),
            "kinds": reviewed["offset_base"].value_counts().to_dict(),
            "note": "body anchors index paragraph.text; footnote anchors index that footnote block's text",
        },
        "population_scan": {
            "anchors_total": int(len(population)),
            "defect_anchors_all": int(len(flagged_all)),
            "defect_anchors_all_share": round(len(flagged_all) / len(population), 4),
            "dedup_pool": int(len(keep)),
            "dedup_defect": int(len(flagged_keep)),
            "dedup_defect_share": round(len(flagged_keep) / len(keep), 4),
            "defect_class_counts_all": population.loc[population["is_defect"], "defect_class"]
                                                .value_counts().to_dict(),
            "defect_class_counts_dedup": flagged_keep["defect_class"].value_counts().to_dict(),
            "dedup_defect_rows": flagged_keep[["anchor_id", "in_footnote", "defect_class",
                                               "flags", "citation_span"]].to_dict("records"),
        },
        "footnote_locator": {
            "footnote_anchors": int(len(locator)),
            "unique": int((locator["ambiguity"] == "unique").sum()),
            "ambiguous": int(len(loc_fn)),
            "ambiguous_share": round(len(loc_fn) / len(locator), 4),
            "unlocatable": int((locator["ambiguity"] == "unlocatable").sum()),
            "dedup_pool": int(len(loc_keep)),
            "dedup_ambiguous": int((loc_keep["ambiguity"] == "ambiguous").sum()),
            "dedup_ambiguous_share": round(
                float((loc_keep["ambiguity"] == "ambiguous").sum()) / max(1, len(loc_keep)), 4),
            "note": "anchor table stores no footnote index, so identical offsets in different "
                    "footnote blocks of the same paragraph cannot be told apart",
        },
        "figure_dash": {
            "mentions_with_u2012": total_mentions,
            "mentions_uncovered_by_anchor": uncovered,
            "uncovered_share": round(uncovered / total_mentions, 4) if total_mentions else 0.0,
            "samples": dash_samples,
        },
    }
    (OUT / "A4_boundary_review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in
                      ["verdict_counts", "usable_share", "usable_wilson95", "defect_wilson95",
                       "offset_basis", "population_scan", "footnote_locator", "figure_dash"]},
                     ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
