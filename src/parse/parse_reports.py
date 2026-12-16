# -*- coding: utf-8 -*-
"""A任务1 步骤2：把 data/raw/*.pdf 解析为段落级 parsed_v1.jsonl。

输出字段（接口约定 3.2，冻结）：
    {"doc_id","para_id","section","section_raw","text",
     "footnotes":[{"fn_id","text"}],"order_in_doc","lines","_bare"}

解析口径：
  * 正文起点：首个含独立罗马数字编号加粗标题（如 "I."）的页面，
    封面/TOC/案件引用表/缩略语表等前置页一律跳过；找不到时回退到
    首个含独立 "Page 1" 页眉的页面；
  * 主章节 = 罗马数字标题行（加粗），section 枚举经 section_titles.csv
    精确映射，失败时按关键词规则兜底，再失败归 OTHER；
  * 段落 = 行首 "N." / "N.M" 编号且非加粗的正文行开始，到下一编号行结束；
    段内 (a)(b) 子项与续行并入 text，行间以空格连接，断行连字符还原；
  * 脚注 = 页底小字号块：6.1pt 行首数字开启一条脚注（编号全报告连续），
    9.4pt 为续行；正文内 6.6pt 上标数字为脚注标记，按页内出现顺序
    与页脚注配对；
  * 正文止于 ANNEX 章节或落款（"Signed in Geneva"）。

用法：python src/parse/parse_reports.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
LEX = ROOT / "data" / "lexicon"
OUT = ROOT / "data" / "parsed" / "parsed_v1.jsonl"

ROMAN_LINE = re.compile(r"^(I{1,3}|IV|V|VI{1,3}|IX|X)\.\s*$")
PARA_START = re.compile(r"^(\d{1,3}(?:\.\d{1,3})?)\.[ ]{1,2}\S")
PARA_NUM_ONLY = re.compile(r"^(\d{1,3}(?:\.\d{1,3})?)\.?\s*$")
# 新式主标题：编号 + 全大写标题（如 "1   INTRODUCTION"、"6   FINDINGS AND CONCLUSIONS"）
NEW_HEADING = re.compile(r"^(\d{1,2}|[IVX]{1,4})[\.\s]+\s*([A-Z][A-Z0-9 ,&()–—'\-:/]{2,70})$")
# 老式主标题：罗马编号 + 单词标题同行（如 "I. Introduction"）
OLD_HEADING_INLINE = re.compile(r"^([IVX]{1,4})\.\s+([A-Z][A-Za-z ,&()–—'\-:/]{2,70})$")
FN_NUM = re.compile(r"^\d+$")
# 行内脚注标记：紧贴字母/引号后的 1-2 位数字（如 "value.2"、"provision12,"），
# 排除 "Article 2.4"、"5.3"、"2007" 这类带空格或数字接数字的写法
FN_MARK_RE = re.compile(
    r"(?:(?<=[a-z)”“])\.(?=\d{1,2}(?:[,.;:!\s]|$))|(?<=[a-z)”“])(?=\d{1,2}(?:[,.;:!\s]|$)))"
    r"(\d{1,2})")
PAGE_HDR = re.compile(r"^Page\s+(i{1,4}|v|iv|vi{1,3}|\d+)$", re.IGNORECASE)
PAGE_HDR2 = re.compile(r"^Page:?\s*\d+\s*/\s*\d+$")

BOLD = 16
SUP = 1

_section_map: dict[str, str] | None = None


def load_section_map() -> dict[str, str]:
    global _section_map
    if _section_map is None:
        _section_map = {}
        with open(LEX / "section_titles.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                _section_map[row["section_raw"].strip().upper()] = row["section"].strip()
    return _section_map


def map_section(title: str, doc_type: str = "", seen_arguments: bool = False) -> str:
    key = re.sub(r"^[\dIVX]+[\.\s]*", "", re.sub(r"\s+", " ", title).strip().upper())
    m = load_section_map()
    if key in m:
        return m[key]
    if "CONCLUSION" in key:
        return "CONCLUSIONS"
    if "FINDINGS" in key:
        return "FINDINGS"
    if "ARGUMENT" in key:
        return "ARGUMENTS"
    if "FACTUAL" in key or "BACKGROUND" in key or "MEASURE" in key:
        return "FACTUAL_ASPECTS"
    # 上诉机构分析章节（"VI. Article 14 of the SCM Agreement: ..." 等）
    if key.startswith("ARTICLE") or re.search(
            r"\b(ANALYSIS|CALCULATION|ALLOCATION|DETERMINATION|ENTRUSTMENT|BENEFIT|"
            r"SPECIFICITY|CAUSATION|OBLIGATION|NON-ATTRIBUTION|EXCLUSION|ADEQUATE|"
            r"INTRODUCTORY|INTERESTED|CONDITIONAL)\b", key):
        return "FINDINGS"
    # 上诉机构报告中 ARGUMENTS 之后、结论之前的章节默认为分析（FINDINGS），
    # 行政性章节（时间表/上诉事项/中期评审）除外
    if doc_type == "AB" and seen_arguments and not re.match(
            r"^(TIME[ -]?LIMITS|ISSUES RAISED|INTERIM REVIEW)", key):
        return "FINDINGS"
    return "OTHER"


def section_number_of(section_raw: str) -> str:
    """主章节编号（罗马或阿拉伯），用于段落号重启时的消歧前缀。"""
    mm = re.match(r"^([IVX]{1,4}|\d{1,2})", section_raw.strip())
    return mm.group(1) if mm else ""


def line_markers(txt: str, spans: list) -> list[str]:
    """行内脚注标记：上标小字号 span + 文本正则两路合并，按位置排序去重。"""
    marks: list[tuple[int, str]] = []
    for s in spans:
        st = s["text"].strip()
        if st and s["size"] <= 6.6 and FN_NUM.match(st) and s["flags"] & SUP:
            pos = txt.find(st)
            marks.append((pos, st))
    for mm in FN_MARK_RE.finditer(txt):
        marks.append((mm.start(), mm.group(1)))
    marks.sort()
    out: list[str] = []
    last_pos = -9
    for pos, digits in marks:
        if pos - last_pos < 3:
            continue  # 同一标记两路命中
        last_pos = pos
        out.append(digits)
    return out


def is_main_heading_line(txt: str, bold: bool) -> bool:
    """主章节标题行判定：加粗 + （新式编号全大写标题 / 老式罗马编号同行标题
    / 独立罗马编号行）。TOC 点线行排除。"""
    if not bold or re.search(r"\.{4,}", txt):
        return False
    if ROMAN_LINE.match(txt):
        return True
    if NEW_HEADING.match(txt):
        return True
    if OLD_HEADING_INLINE.match(txt):
        return True
    return False


def heading_title_of(txt: str) -> str:
    """从主标题行提取编号+标题（保持原文）。"""
    m = NEW_HEADING.match(txt) or OLD_HEADING_INLINE.match(txt)
    return txt if m else txt


def body_start_page(doc: fitz.Document) -> int:
    """正文起点 = 首个同时含主章节标题与段落编号行的页面（TOC 页只有标题）。

    TOC 页的 "I."、"ANNEX A" 也是加粗行，但同页没有 "1.1"/"1." 段落编号。
    """
    first_heading_page = None
    for pno in range(doc.page_count):
        has_heading = has_para = has_page1 = False
        for b in doc[pno].get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for l in b["lines"]:
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                txt = "".join(s["text"] for s in spans).strip()
                bold = any(s["flags"] & BOLD for s in spans)
                if is_main_heading_line(txt, bold):
                    has_heading = True
                elif not bold and (PARA_NUM_ONLY.match(txt) or PARA_START.match(txt)):
                    has_para = True
                if txt.lower() == "page 1":
                    has_page1 = True
        if has_heading and has_para:
            return pno
        if has_heading and first_heading_page is None:
            first_heading_page = pno
    # 回退1：标题 + "Page 1" 页眉；回退2：首个标题页
    for pno in range(doc.page_count):
        has_heading = has_page1 = False
        for b in doc[pno].get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for l in b["lines"]:
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                txt = "".join(s["text"] for s in spans).strip()
                bold = any(s["flags"] & BOLD for s in spans)
                if is_main_heading_line(txt, bold):
                    has_heading = True
                if txt.lower() == "page 1":
                    has_page1 = True
        if has_heading and has_page1:
            return pno
    return first_heading_page if first_heading_page is not None else 0


def join_lines(lines: list[str]) -> str:
    """行间空格连接；行尾连字符 + 下一行小写开头时还原断词。"""
    out: list[str] = []
    for ln in lines:
        cur = ln.strip()
        if not cur:
            continue
        if out and out[-1].endswith("-") and cur[:1].islower() and not cur[:1].isdigit():
            out[-1] = out[-1][:-1] + cur
        else:
            out.append(cur)
    return " ".join(out)


_TITLE_FUNC_WORDS = {"in", "the", "of", "and", "for", "as", "to", "a", "by", "with", "on"}


def is_title_block(text: str) -> bool:
    """整段形如 'Simple Zeroing, As Such, in Periodic Reviews' 的标题块
    （无句末标点、除功能词/罗马子项外单词均首字母大写；<=2 词视作标签行）。"""
    if not text or re.search(r"[.;!?]\s*$", text):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z0-9'&\-]*|[0-9.]+|\([ivx]+\)", text)
    if len(words) < 2:
        return False
    for w in words:
        if re.fullmatch(r"[0-9.]+", w) or re.fullmatch(r"\([ivx]+\)", w):
            continue
        if w.lower() in _TITLE_FUNC_WORDS:
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z0-9'&\-]*", w):
            return False
    return True


def is_short_label(text: str) -> bool:
    """'1.' 编号后仅跟一两个词（如 'Chile'）的标签行，不是段落。"""
    return len(text.split()) <= 2


def page_footnotes(fn_blocks: list[dict]) -> list[dict]:
    """把页底脚注块切成逐条脚注 [{fn_id,text}]。"""
    fns: list[dict] = []
    fn_id, fn_lines = "", []
    for b in fn_blocks:
        for l in b["lines"]:
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            txt = "".join(s["text"] for s in spans).strip()
            first_size = min(s["size"] for s in spans)
            m = re.match(r"^(\d+)(.*)$", txt)
            if m and first_size <= 7.0:
                if fn_id:
                    fns.append({"fn_id": fn_id, "text": join_lines(fn_lines)})
                fn_id = m.group(1)
                fn_lines = [m.group(2).strip()] if m.group(2).strip() else []
            else:
                fn_lines.append(txt)
    if fn_id:
        fns.append({"fn_id": fn_id, "text": join_lines(fn_lines)})
    return fns


def parse_doc(pdf_path: Path, doc_id: str, doc_type: str = "") -> list[dict]:
    doc = fitz.open(str(pdf_path))
    start = body_start_page(doc)
    records: list[dict] = []
    cur: dict | None = None
    section, section_raw = "OTHER", ""
    seen_arguments = False
    last_num: tuple[int, ...] | None = None  # 段落号重启检测
    restart_active = False  # 重启序列持续前缀
    restart_run = 0  # 同一章节内第几次重启（II.1..5、II.2.1..5 消歧）
    stopped = False

    def para_key(n: str) -> tuple[int, ...]:
        return tuple(int(x) for x in n.split("."))

    def flush() -> None:
        nonlocal cur, last_num, restart_active, restart_run
        if cur is not None:
            lines = cur["lines"]
            if cur.get("_bare"):
                # 剥离段首的子标题/标签行（如 "1." 后跟 "As Applied Claims"）
                stripped = 0
                while (lines and stripped < 2
                       and (is_title_block(lines[0]) or is_short_label(lines[0]))):
                    lines = lines[1:]
                    stripped += 1
                if not lines:
                    cur = None
                    return
            text = join_lines(lines)
            cur["text"] = text
            # 段落号重启（如上诉机构报告结论节按 1..5 编号）：加 "{章节}r{轮}-"
            # 前缀保证唯一（与印刷体 "4.1" 区分开）；重启序列内沿用前缀
            num = para_key(cur["para_id"])
            restarted = last_num is not None and num <= last_num
            if restarted:
                restart_run += 1
                restart_active = True
            if restarted or restart_active:
                sec_no = section_number_of(cur["section_raw"])
                if sec_no:
                    cur["para_id"] = f"{sec_no}r{restart_run}-{cur['para_id']}"
                restart_active = bool(sec_no)
            if last_num is None or num > last_num:
                last_num = num
            records.append(cur)
            cur = None

    for pno in range(start, doc.page_count):
        if stopped:
            break
        page = doc[pno]
        blocks = [b for b in page.get_text("dict")["blocks"] if b["type"] == 0]
        body_blocks, fn_blocks = [], []
        for b in blocks:
            first = b["lines"][0]["spans"][0] if b["lines"] else None
            if first is not None and first["size"] <= 7.0 and FN_NUM.match(first["text"].strip()):
                fn_blocks.append(b)
            else:
                body_blocks.append(b)
        p_fns = page_footnotes(fn_blocks)
        recs_at_page_start = len(records)

        for b in body_blocks:
            for l in b["lines"]:
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                txt = "".join(s["text"] for s in spans).strip()
                bold = any(s["flags"] & BOLD for s in spans)

                if txt.startswith("WT/DS") and len(txt) < 45 and "Page" not in txt:
                    continue
                if PAGE_HDR.match(txt) or PAGE_HDR2.match(txt):
                    continue
                # 主章节标题（新式同行 / 老式罗马编号行）
                if is_main_heading_line(txt, bold):
                    flush()
                    restart_active = False
                    restart_run = 0
                    section_raw = txt
                    section = map_section(section_raw, doc_type, seen_arguments)
                    if section == "ARGUMENTS":
                        seen_arguments = True
                    if section_raw.upper().startswith("ANNEX"):
                        stopped = True
                        break
                    continue
                # 老式：紧跟 "I." 编号行的加粗标题文字
                if (bold and section_raw and ROMAN_LINE.match(section_raw)
                        and re.match(r"^[A-Z(]", txt)):
                    section_raw += " " + txt
                    section = map_section(section_raw, doc_type, seen_arguments)
                    if section == "ARGUMENTS":
                        seen_arguments = True
                    continue
                if bold and re.match(r"^ANNEX", txt, re.IGNORECASE) and not re.search(r"\.{4,}", txt):
                    flush()
                    stopped = True
                    break
                if "Signed in Geneva" in txt:
                    flush()
                    stopped = True
                    break
                if bold and (PARA_START.match(txt) or PARA_NUM_ONLY.match(txt)
                             or re.match(r"^[A-Z]\.\s", txt)):
                    continue  # 子标题（如 "1. Simple Zeroing..."/"A. Claims..."），非段落
                m = PARA_START.match(txt) or PARA_NUM_ONLY.match(txt)
                if m:
                    flush()
                    bare = bool(PARA_NUM_ONLY.match(txt))
                    first_line = ("" if bare
                                  else re.sub(r"^\d{1,3}(?:\.\d{1,3})?\.\s+", "", txt))
                    cur = {"doc_id": doc_id, "para_id": m.group(1),
                           "section": section, "section_raw": section_raw,
                           "lines": [] if bare else [first_line],
                           "_bare": bare,
                           "_markers": line_markers(txt, spans)}
                    continue
                if bold and cur is not None and not cur["lines"]:
                    continue  # 段落首行加粗标题（子标题），不入正文
                if cur is not None:
                    cur["lines"].append(txt)
                    cur["_markers"].extend(line_markers(txt, spans))
            if stopped:
                break

        # 页尾：本页新建段落里的标记按出现顺序与本页脚注配对
        if p_fns:
            new_markers: list[tuple[int, str]] = []
            for ri in range(recs_at_page_start, len(records)):
                for mk in records[ri]["_markers"]:
                    new_markers.append((ri, mk))
            for k, (ri, mk) in enumerate(new_markers):
                if k < len(p_fns):
                    records[ri].setdefault("_fns", []).append(p_fns[k])

    flush()

    out_records = []
    for rec in records:
        fns = rec.pop("_fns", [])
        rec.pop("_markers", None)
        seen, uniq = set(), []
        for f in fns:
            if f["fn_id"] not in seen:
                seen.add(f["fn_id"])
                uniq.append(f)
        if rec["text"].strip():
            rec["order_in_doc"] = len(out_records) + 1
            rec["footnotes"] = uniq
            out_records.append(rec)
    return out_records


def main() -> int:
    manifest = [r for r in csv.DictReader(open(ROOT / "data" / "manifest.csv", encoding="utf-8"))
                if r["included"] == "true"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for row in manifest:
            doc_id = row["doc_id"]
            pdf = RAW / f"{doc_id}.pdf"
            if not pdf.exists():
                print(f"[SKIP] {doc_id} (无 PDF)")
                continue
            recs = parse_doc(pdf, doc_id, row["doc_type"])
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            secs: dict[str, int] = {}
            for r in recs:
                secs[r["section"]] = secs.get(r["section"], 0) + 1
            flag = " <-- 检查!" if len(recs) < 50 else ""
            print(f"{doc_id}: {len(recs)} paras  sections={secs}{flag}")
            total += len(recs)
    print(f"\nparsed_v1.jsonl 共 {total} 段 -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
