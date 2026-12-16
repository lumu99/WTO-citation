# -*- coding: utf-8 -*-
"""锚点定位器：给一个 anchor_id，返回它在原文中的基准文本与精确切片。

背景（做高亮/证据链前必读）：
  anchors 的 char_start/char_end 不是同一种文本上的偏移。
  - 正文锚点（in_footnote=false）：偏移索引 data/parsed/parsed_v1.jsonl 中该段落的 text；
  - 脚注锚点（in_footnote=true）：偏移索引该段落 footnotes[footnote_index].text。
  用错基准会得到空串或错位，且不会报错——这是 Web 高亮"明明有锚点却什么都显示不出来"的根因。

优先读 data/anchors/anchors_v2.csv（含 footnote_index / footnote_fn_id）；
若只有 anchors_v1.csv，则在偏移唯一时才定位，多候选一律标记 ambiguous，不静默取第一条。

页码映射：加载 data/parsed/para_page_map_v1.csv 和 fn_page_map_v1.csv（由
src/parse/build_page_map.py 生成）。resolve() 和 evidence() 的返回值包含
page_pdf_start / page_pdf_end / page_printed（正文锚点）或 page_pdf / page_printed
（脚注锚点）。页映射文件不存在时降级为 page=0，不影响切片功能。

用法：
  from anchor_locator import AnchorLocator
  loc = AnchorLocator()
  r = loc.resolve("DS471_AB_2017#5r20-5.20#02")
  r["slice"] == r["citation_span"]      # True
  r["footnote_index"], r["footnote_fn_id"], r["basis"]
  r["page_pdf"], r["page_printed"]      # 脚注锚点的 PDF 页码

  loc.page_for("DS344_PANEL_2008#3.2#01")
  # -> {"page_pdf_start": 11, "page_pdf_end": 11, "page_printed": "1"}

自检：
  python src/extract/anchor_locator.py            # 全量 3,155 条复核 + 页码覆盖
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANCHORS_V2 = ROOT / "data" / "anchors" / "anchors_v2.csv"
ANCHORS_V1 = ROOT / "data" / "anchors" / "anchors_v1.csv"
PARSED = ROOT / "data" / "parsed" / "parsed_v1.jsonl"
PARA_PAGE_MAP = ROOT / "data" / "parsed" / "para_page_map_v1.csv"
FN_PAGE_MAP = ROOT / "data" / "parsed" / "fn_page_map_v1.csv"


def _is_true(v) -> bool:
    return str(v).strip().lower() == "true"


class AnchorLocator:
    """锚点 -> (基准文本, 精确切片, 脚注归属)。"""

    def __init__(self, anchors_path: Path | str | None = None,
                 parsed_path: Path | str | None = None):
        path = (Path(anchors_path).resolve() if anchors_path
                else (ANCHORS_V2 if ANCHORS_V2.exists() else ANCHORS_V1))
        self.anchors_path = path
        self.has_footnote_index = "footnote_index" in pd.read_csv(path, nrows=0).columns
        self.anchors = pd.read_csv(path, dtype={"para_id": str}).set_index("anchor_id")
        self.parsed: dict[tuple[str, str], dict] = {}
        with open(Path(parsed_path) if parsed_path else PARSED, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.parsed[(r["doc_id"], str(r["para_id"]))] = r
        # 页码映射（可选，文件不存在时降级）
        self.para_page_map: dict[tuple[str, str], dict] = {}
        self.fn_page_map: dict[tuple[str, str, str], dict] = {}
        self.has_page_map = False
        if PARA_PAGE_MAP.exists():
            with open(PARA_PAGE_MAP, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.para_page_map[(r["doc_id"], r["para_id"])] = r
            self.has_page_map = True
        if FN_PAGE_MAP.exists():
            with open(FN_PAGE_MAP, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.fn_page_map[(r["doc_id"], r["para_id"], r["fn_id"])] = r

    def _page_info(self, doc_id: str, para_id: str, fn_id: str | None = None) -> dict:
        """查页码：脚注锚点优先用 fn_page_map，否则用 para_page_map。"""
        info = {"page_pdf_start": 0, "page_pdf_end": 0,
                "page_printed_start": "", "page_printed_end": "",
                "page_pdf": 0, "page_printed": ""}
        if fn_id:
            fm = self.fn_page_map.get((doc_id, para_id, str(fn_id)))
            if fm:
                info["page_pdf"] = int(fm["page_pdf"]) if fm["page_pdf"] else 0
                info["page_printed"] = fm.get("page_printed", "")
        pm = self.para_page_map.get((doc_id, para_id))
        if pm:
            info["page_pdf_start"] = int(pm["page_pdf_start"]) if pm["page_pdf_start"] else 0
            info["page_pdf_end"] = int(pm["page_pdf_end"]) if pm["page_pdf_end"] else 0
            info["page_printed_start"] = pm.get("page_printed_start", "")
            info["page_printed_end"] = pm.get("page_printed_end", "")
            # 脚注锚点如果 fn_page_map 没命中，用段落页做兜底
            if fn_id and info["page_pdf"] == 0:
                info["page_pdf"] = info["page_pdf_start"]
                info["page_printed"] = info["page_printed_start"]
        return info

    # ------------------------------------------------------------------ 单条
    def resolve(self, anchor_id: str) -> dict:
        if anchor_id not in self.anchors.index:
            raise KeyError(f"unknown anchor_id: {anchor_id}")
        row = self.anchors.loc[anchor_id]
        rec = self.parsed.get((row["doc_id"], str(row["para_id"])))
        in_fn = _is_true(row["in_footnote"])
        # 页码查询：用 anchors 行的 doc_id/para_id/footnote_fn_id 先查
        fn_id_hint = None
        if self.has_footnote_index and pd.notna(row.get("footnote_fn_id")):
            fn_id_hint = str(row["footnote_fn_id"])
        pg = self._page_info(row["doc_id"], str(row["para_id"]),
                             fn_id_hint if in_fn else None)
        out = {
            "anchor_id": anchor_id,
            "doc_id": row["doc_id"],
            "para_id": str(row["para_id"]),
            "citation_span": str(row["citation_span"]),
            "char_start": int(row["char_start"]),
            "char_end": int(row["char_end"]),
            "in_footnote": in_fn,
            "basis": None,            # "paragraph" | "footnote"
            "footnote_index": None,
            "footnote_fn_id": None,
            "locator_status": None,
            "text": None,
            "slice": None,
            "ok": False,
            "warning": None,
            # 页码字段（has_page_map=False 时全为 0/空）
            "page_pdf_start": pg["page_pdf_start"],
            "page_pdf_end": pg["page_pdf_end"],
            "page_printed_start": pg["page_printed_start"],
            "page_printed_end": pg["page_printed_end"],
            "page_pdf": pg["page_pdf"],
            "page_printed": pg["page_printed"],
        }
        if rec is None:
            out["warning"] = "paragraph_not_in_parsed"
            return out

        if not out["in_footnote"]:
            text = rec.get("text") or ""
            out.update(basis="paragraph", locator_status="not_applicable",
                       text=text, slice=text[out["char_start"]:out["char_end"]])
            out["ok"] = out["slice"] == out["citation_span"]
            if not out["ok"]:
                out["warning"] = "body_slice_mismatch"
            return out

        blocks = rec.get("footnotes") or []
        idx = None
        status = row.get("footnote_locator_status") if self.has_footnote_index else None
        if self.has_footnote_index and pd.notna(row.get("footnote_index")) \
                and str(row.get("footnote_index")) != "":
            idx = int(row["footnote_index"])
        if idx is None:
            # 兜底：偏移层面唯一才敢用；多候选标记 ambiguous 由调用方提示用户
            cands = [j for j, b in enumerate(blocks)
                     if 0 <= out["char_start"] <= out["char_end"] <= len(b.get("text") or "")
                     and (b.get("text") or "")[out["char_start"]:out["char_end"]] == out["citation_span"]]
            if len(cands) == 1:
                idx, status = cands[0], "unique_by_offset_fallback"
            else:
                out["locator_status"] = "ambiguous" if cands else "unlocatable"
                out["warning"] = ("footnote_ambiguous_no_index" if cands
                                  else "footnote_block_not_found")
                return out

        if idx >= len(blocks):
            out["warning"] = "footnote_index_out_of_range"
            out["locator_status"] = "unlocatable"
            return out
        block = blocks[idx]
        text = block.get("text") or ""
        out.update(
            basis="footnote", footnote_index=idx, footnote_fn_id=block.get("fn_id"),
            locator_status=status or "unique_by_offset", text=text,
            slice=text[out["char_start"]:out["char_end"]],
        )
        # 用解析出的实际 fn_id 刷新脚注页码（比 anchors 行的 fn_id_hint 更准）
        actual_fn_id = block.get("fn_id")
        if actual_fn_id and str(actual_fn_id) != str(fn_id_hint):
            fm = self.fn_page_map.get(
                (row["doc_id"], str(row["para_id"]), str(actual_fn_id)))
            if fm and fm["page_pdf"]:
                out["page_pdf"] = int(fm["page_pdf"])
                out["page_printed"] = fm.get("page_printed", "")
        out["ok"] = out["slice"] == out["citation_span"]
        if not out["ok"]:
            out["warning"] = "footnote_slice_mismatch"
        return out

    # ------------------------------------------------------------------ 页码
    def page_for(self, anchor_id: str) -> dict:
        """返回锚点的 PDF 页码信息（不解析文本，只查映射表）。

        正文锚点返回 page_pdf_start / page_pdf_end / page_printed_start / page_printed_end。
        脚注锚点额外返回 page_pdf / page_printed（脚注所在页）。
        页映射不存在时全为 0 / 空串。
        """
        if anchor_id not in self.anchors.index:
            raise KeyError(f"unknown anchor_id: {anchor_id}")
        row = self.anchors.loc[anchor_id]
        in_fn = _is_true(row["in_footnote"])
        fn_id_hint = None
        if self.has_footnote_index and pd.notna(row.get("footnote_fn_id")):
            fn_id_hint = str(row["footnote_fn_id"])
        pg = self._page_info(row["doc_id"], str(row["para_id"]),
                             fn_id_hint if in_fn else None)
        return pg

    # ------------------------------------------------------------------ 批量
    def self_check(self) -> dict:
        """全量复核：每条锚点都应精确取回 citation_span，且能给出页码。"""
        stats = {"total": 0, "ok": 0, "bad": 0, "ambiguous": 0,
                 "body_ok": 0, "footnote_ok": 0, "warnings": {},
                 "page_mapped": 0, "page_missing": 0, "has_page_map": self.has_page_map}
        for aid in self.anchors.index:
            r = self.resolve(aid)
            stats["total"] += 1
            if r["ok"]:
                stats["ok"] += 1
                stats["body_ok" if not r["in_footnote"] else "footnote_ok"] += 1
            else:
                stats["bad"] += 1
                w = r["warning"] or "unknown"
                stats["warnings"][w] = stats["warnings"].get(w, 0) + 1
                if w == "footnote_ambiguous_no_index":
                    stats["ambiguous"] += 1
            # 页码覆盖统计
            has_page = (r["page_pdf_start"] > 0 if not r["in_footnote"]
                        else r["page_pdf"] > 0)
            if has_page:
                stats["page_mapped"] += 1
            else:
                stats["page_missing"] += 1
        try:
            shown = self.anchors_path.relative_to(ROOT)
        except ValueError:
            shown = self.anchors_path
        stats["anchors_file"] = str(shown)
        stats["has_footnote_index"] = self.has_footnote_index
        return stats

    def evidence(self, anchor_id: str, before: int = 160, after: int = 160) -> dict:
        """返回可展示的证据三段：基准文本中的前文 / 片段 / 后文。"""
        r = self.resolve(anchor_id)
        if r["text"] is None:
            return r
        cs, ce = r["char_start"], r["char_end"]
        r["context_pre"] = r["text"][max(0, cs - before):cs]
        r["context_post"] = r["text"][ce:ce + after]
        return r


if __name__ == "__main__":
    loc = AnchorLocator()
    print(json.dumps(loc.self_check(), ensure_ascii=False, indent=1))
    demo = "DS471_AB_2017#5r20-5.20#02"
    if demo in loc.anchors.index:
        e = loc.evidence(demo)
        pg = (f"p{e['page_pdf']}" if e.get("page_pdf")
              else f"p{e['page_pdf_start']}-{e['page_pdf_end']}")
        print(f"\n{demo}\n  basis={e['basis']} index={e['footnote_index']} "
              f"fn_id={e['footnote_fn_id']} ok={e['ok']} page={pg}\n"
              f"  span={e['citation_span']!r}\n"
              f"  pre=...{e['context_pre'][-60:]!r}\n  post={e['context_post'][:60]!r}...")
    # 正文锚点 demo
    demo2 = "DS344_PANEL_2008#3.2#01"
    if demo2 in loc.anchors.index:
        e2 = loc.evidence(demo2)
        print(f"\n{demo2}\n  basis={e2['basis']} ok={e2['ok']} "
              f"page=p{e2['page_pdf_start']} printed={e2['page_printed_start']!r}\n"
              f"  span={e2['citation_span']!r}")
