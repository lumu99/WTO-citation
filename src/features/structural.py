"""Three groups of structural features for citation-function classification.

Groups (switchable for ablations A1-A3; historical design draft archived in process):
  section   章节位置       one-hot section, in_findings, relative position
  citation  引用对象属性   cited report type / agreement area, party overlap,
                           article overlap, same-dispute, year gap
  marker    话语标记       3 category counts + 6 booleans

Input is one annotation record (CONVENTIONS 3.4). Paragraph positions come
from parsed_v1.jsonl when available; cited-case attributes come from
data/lexicon/case_metadata.csv.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from normalize.case_lookup import (  # noqa: E402
    LEXICON_DIR,
    CaseLookup,
    ds_number_of,
    load_case_metadata,
)

SECTIONS = ["FACTUAL_ASPECTS", "ARGUMENTS", "FINDINGS", "CONCLUSIONS"]  # OTHER = baseline
REPORT_TYPES = ["PANEL", "AB", "OTHER"]  # "" = baseline
AREAS = ["ADA", "SCM", "SA"]
MARKER_CATEGORIES = ["ADOPT", "DISTINGUISH", "DEPART"]
TRADE_REMEDY_ARTICLE_PREFIXES = ("A6_", "A18_", "A20_")

FEATURE_GROUPS: dict[str, list[str]] = {
    "section": [f"sec_{s}" for s in SECTIONS] + ["in_findings", "rel_position", "rel_position_missing"],
    "citation": [f"cited_type_{t}" for t in REPORT_TYPES]
    + [f"cited_area_{a}" for a in AREAS]
    + ["cited_unresolved", "same_agreement", "article_jaccard", "shares_article",
       "same_respondent", "same_complainant", "same_dispute", "citing_is_ab", "year_gap"],
    "marker": [f"mk_{c.lower()}_count" for c in MARKER_CATEGORIES]
    + ["mk_neg_adjacent", "mk_modal_may", "mk_modal_should", "mk_modal_must",
       "mk_in_anchor_sentence", "mk_party_voice"],
}
ALL_GROUPS = list(FEATURE_GROUPS)

NEGATION_RE = re.compile(r"\b(?:not|no|never|neither|nor|cannot|without)\b|n't\b", re.I)
MODAL_RES = {m: re.compile(rf"\b{m}\b", re.I) for m in ("may", "should", "must")}
PARTY_VOICE_RE = re.compile(
    r"\b(?:argues?|argued|submits?|submitted|contends?|contended|claims?|claimed|asserts?|asserted|"
    r"alleges?|alleged|maintains?|according to (?:the )?(?:complainant|respondent|appellant|appellee)|"
    r"in (?:its|their) view|requests? the (?:panel|appellate body))\b",
    re.I,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+(?=[A-Z(\"\u201c\u2018])")
EU_NAMES = {"european union", "european communities", "ec", "eu"}


# ------------------------------------------------------------------ text utils
def split_context(context_window: str) -> list[str]:
    return [p for p in context_window.split("\n\n") if p.strip()] or [context_window]


def locate_anchor(record: dict) -> tuple[str, int]:
    """Return (anchor paragraph text, char offset of citation_span in the window).

    context_window = prev + "\\n\\n" + anchor paragraph + "\\n\\n" + next. When the
    split is ambiguous (first/last paragraph of a document), the part containing
    citation_span nearest to the middle is used.
    """
    window = record.get("context_window", "") or ""
    span = (record.get("citation_span") or "").strip()
    parts = split_context(window)
    starts, pos = [], 0
    for p in parts:
        pos = window.find(p, pos)
        starts.append(pos)
        pos += len(p)
    mid = len(parts) // 2
    order = sorted(range(len(parts)), key=lambda i: abs(i - mid))
    for i in order:
        if span and span in parts[i]:
            return parts[i], starts[i] + parts[i].index(span)
    i = mid if len(parts) == 3 else order[0]
    return parts[i], starts[i] + len(parts[i]) // 2


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]


def anchor_sentence(paragraph: str, span: str) -> str:
    sents = sentences(paragraph)
    for s in sents:
        if span and span in s:
            return s
    return sents[0] if sents else paragraph


# -------------------------------------------------------------------- lexicons
@dataclass
class MarkerLexicon:
    patterns: list[tuple[re.Pattern, str]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path = LEXICON_DIR / "discourse_markers.csv") -> "MarkerLexicon":
        lex = cls()
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                words = [re.escape(w) for w in row["marker"].strip().split()]
                rx = re.compile(r"\b" + r"\s+".join(words) + r"\b", re.I)
                lex.patterns.append((rx, row["category"].strip().upper()))
        # longer phrases first so 'see no reason to depart' can shadow 'depart from'
        lex.patterns.sort(key=lambda p: -len(p[0].pattern))
        return lex

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """Non-overlapping hits (start, end, category), longest phrase wins."""
        hits: list[tuple[int, int, str]] = []
        for rx, cat in self.patterns:
            for m in rx.finditer(text):
                if all(m.end() <= s or m.start() >= e for s, e, _ in hits):
                    hits.append((m.start(), m.end(), cat))
        return sorted(hits)


def load_section_map(path: Path = LEXICON_DIR / "section_titles.csv") -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as f:
        return {row["section_raw"].strip().upper(): row["section"].strip() for row in csv.DictReader(f)}


def map_section(section_raw: str, table: dict[str, str]) -> str:
    """'7 FINDINGS' / 'VI. Analysis of the Appellate Body' -> enum value."""
    title = re.sub(r"^\s*(?:[IVXLC]+|\d+(?:\.\d+)*|[A-Z])[.)]?\s+", "", section_raw.strip())
    title = re.sub(r"\s+", " ", title).strip(" .:").upper().replace("\u2019", "'")
    if title in table:
        return table[title]
    if "ARGUMENT" in title or "CLAIMS OF ERROR" in title or "APPELLANT" in title:
        return "ARGUMENTS"
    if title.startswith("CONCLUSION") or "RECOMMENDATION" in title:
        return "CONCLUSIONS"
    if title.startswith("FINDINGS") or title.startswith("ANALYSIS"):
        return "FINDINGS"
    if "FACTUAL" in title or "MEASURES AT ISSUE" in title:
        return "FACTUAL_ASPECTS"
    return "OTHER"


class ParsedIndex:
    """(doc_id, para_id) -> relative position in document, from parsed_v1.jsonl."""

    def __init__(self, positions: dict[tuple[str, str], float] | None = None):
        self.positions = positions or {}

    @classmethod
    def load(cls, path: Path | None) -> "ParsedIndex":
        if not path or not Path(path).exists():
            return cls()
        orders: dict[str, dict[str, int]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    orders.setdefault(p["doc_id"], {})[str(p["para_id"])] = int(p["order_in_doc"])
        positions = {}
        for doc_id, paras in orders.items():
            hi = max(paras.values()) or 1
            for para_id, order in paras.items():
                positions[(doc_id, para_id)] = order / hi
        return cls(positions)

    def rel_position(self, doc_id: str, para_id: str) -> float | None:
        return self.positions.get((doc_id, para_id))


# ------------------------------------------------------------------- extractor
def _names(value: str) -> set[str]:
    out = set()
    for n in re.split(r"[;|,]", value or ""):
        n = n.strip().lower()
        if n:
            out.add("european union" if n in EU_NAMES else n)
    return out


def _para_id(record: dict) -> str:
    parts = (record.get("anchor_id") or "").split("#")
    return parts[1] if len(parts) >= 3 else ""


class StructuralFeatureExtractor:
    def __init__(self, groups: list[str] | None = None, parsed_path: Path | None = None,
                 lexicon_dir: Path = LEXICON_DIR):
        self.groups = list(groups) if groups is not None else ALL_GROUPS
        unknown = set(self.groups) - set(FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups: {sorted(unknown)}")
        self.markers = MarkerLexicon.load(lexicon_dir / "discourse_markers.csv")
        self.section_map = load_section_map(lexicon_dir / "section_titles.csv")
        self.case_meta = load_case_metadata(lexicon_dir / "case_metadata.csv")
        self.lookup = CaseLookup.load(lexicon_dir / "case_dictionary.csv")
        self.parsed = ParsedIndex.load(parsed_path)

    @property
    def feature_names(self) -> list[str]:
        return [n for g in self.groups for n in FEATURE_GROUPS[g]]

    def transform(self, records: list[dict]) -> list[list[float]]:
        names = self.feature_names
        return [[feats[n] for n in names] for feats in map(self.extract, records)]

    def extract(self, record: dict) -> dict[str, float]:
        feats: dict[str, float] = {}
        if "section" in self.groups:
            feats.update(self._section(record))
        if "citation" in self.groups:
            feats.update(self._citation(record))
        if "marker" in self.groups:
            feats.update(self._marker(record))
        return feats

    # -- 章节位置
    def _section(self, r: dict) -> dict[str, float]:
        section = r.get("section") or "OTHER"
        if section not in SECTIONS + ["OTHER"]:
            section = map_section(section, self.section_map)
        rel = self.parsed.rel_position(r.get("doc_id", ""), _para_id(r))
        f = {f"sec_{s}": float(section == s) for s in SECTIONS}
        f["in_findings"] = float(section in ("FINDINGS", "CONCLUSIONS"))
        f["rel_position"] = rel if rel is not None else 0.5
        f["rel_position_missing"] = float(rel is None)
        return f

    # -- 引用对象属性
    def _citation(self, r: dict) -> dict[str, float]:
        cited_id = r.get("cited_case_id") or self.lookup.resolve(
            r.get("citation_span", ""), context=r
        )[0]
        cited = self.case_meta.get(cited_id, {})
        citing_ds = ds_number_of(r.get("doc_id", ""))
        citing = self.case_meta.get(citing_ds, {})
        cited_type = r.get("cited_report_type") or ""

        f = {f"cited_type_{t}": float(cited_type == t) for t in REPORT_TYPES}
        cited_areas = set(filter(None, cited.get("agreement_area", "").split("|")))
        for a in AREAS:
            f[f"cited_area_{a}"] = float(a in cited_areas)
        f["cited_unresolved"] = float(not cited)
        f["same_agreement"] = float(bool(r.get("agreement_area")) and r.get("agreement_area") in cited_areas)

        def tr_articles(meta: dict) -> set[str]:
            return {a for a in meta.get("article_codes", "").split("|") if a.startswith(TRADE_REMEDY_ARTICLE_PREFIXES)}

        a_cited, a_citing = tr_articles(cited), tr_articles(citing)
        union = a_cited | a_citing
        f["article_jaccard"] = len(a_cited & a_citing) / len(union) if union else 0.0
        f["shares_article"] = float(bool(a_cited & a_citing))
        f["same_respondent"] = float(bool(_names(r.get("respondent", "")) & _names(cited.get("respondent", ""))))
        f["same_complainant"] = float(bool(_names(r.get("complainant", "")) & _names(cited.get("complainant", ""))))
        f["same_dispute"] = float(bool(cited_id) and cited_id == citing_ds)
        f["citing_is_ab"] = float("_AB_" in (r.get("doc_id") or ""))
        gap = 0.0
        if cited.get("first_report_year") and r.get("report_year"):
            gap = (int(r["report_year"]) - int(cited["first_report_year"])) / 10.0
        f["year_gap"] = min(max(gap, 0.0), 3.0)
        return f

    # -- 话语标记
    def _marker(self, r: dict) -> dict[str, float]:
        paragraph, _ = locate_anchor(r)
        span = r.get("citation_span", "")
        sentence = anchor_sentence(paragraph, span)
        hits = self.markers.find(paragraph)

        f = {f"mk_{c.lower()}_count": math.log1p(sum(1 for *_, cat in hits if cat == c)) for c in MARKER_CATEGORIES}
        neg = False
        for start, _, _ in hits:
            preceding = paragraph[:start].split()[-3:]
            if NEGATION_RE.search(" ".join(preceding)):
                neg = True
                break
        f["mk_neg_adjacent"] = float(neg)
        for m, rx in MODAL_RES.items():
            f[f"mk_modal_{m}"] = float(bool(rx.search(sentence)))
        f["mk_in_anchor_sentence"] = float(bool(self.markers.find(sentence)))
        f["mk_party_voice"] = float(bool(PARTY_VOICE_RE.search(sentence)))
        return f

    # -- evidence for the demo interface (CONVENTIONS 5)
    def evidence_sentence(self, record: dict) -> str:
        paragraph, _ = locate_anchor(record)
        span = record.get("citation_span", "")
        sents = sentences(paragraph)
        anchor = anchor_sentence(paragraph, span)
        if self.markers.find(anchor):
            return anchor
        idx = sents.index(anchor) if anchor in sents else 0
        for j in sorted(range(len(sents)), key=lambda j: abs(j - idx)):
            if abs(j - idx) <= 1 and self.markers.find(sents[j]):
                return sents[j]
        return anchor


if __name__ == "__main__":
    demo = {
        "anchor_id": "DS350_AB_2009#6.12#01",
        "doc_id": "DS350_AB_2009",
        "context_window": (
            "The European Communities argues that the Panel erred.\n\n"
            "We see no reason to depart from the reasoning in US \u2013 Stainless Steel (Mexico). "
            "Unlike in DS322, the facts here differ.\n\nWe therefore conclude."
        ),
        "citation_span": "US \u2013 Stainless Steel (Mexico)",
        "cited_case_id": "DS344",
        "cited_report_type": "AB",
        "section": "FINDINGS",
        "agreement_area": "ADA",
        "complainant": "European Communities",
        "respondent": "United States",
        "report_year": 2009,
    }
    ext = StructuralFeatureExtractor()
    for k, v in ext.extract(demo).items():
        print(f"{k:24s} {v:.3f}")
    print("evidence:", ext.evidence_sentence(demo))
