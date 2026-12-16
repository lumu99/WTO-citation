"""Shared helpers for WTO case-name normalisation.

Resolution order follows the project technical document:
1. An explicit DS number in the cited string.
2. Normalized exact alias or contained alias (longest match wins).
3. Fuzzy alias match at a minimum similarity of 0.85.
4. If a title is ambiguous, use the citing record's agreement area when it
   uniquely identifies one candidate. Otherwise return ('', '') rather than
   assigning an arbitrary DS number.

The return type stays ``(cited_case_id, cited_case_short)`` for existing callers.
"""
from __future__ import annotations

import csv
import html
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEXICON_DIR = PROJECT_ROOT / "data" / "lexicon"
CASE_DICTIONARY_PATH = LEXICON_DIR / "case_dictionary.csv"
CASE_METADATA_PATH = LEXICON_DIR / "case_metadata.csv"

FUZZY_THRESHOLD = 0.85
_HYPHENS_RE = re.compile("[\u2010\u2011]")
_SEPARATOR_RE = re.compile("\\s*[\u2012\u2013\u2014\u2015\u2212]\\s*|\\s+-\\s+")
_LEADING_HYPHEN_RE = re.compile(r"^((?:[^\s-]+ ){0,2}[^\s-]+)-(?=\S)")
_WRAPPER_RE = re.compile(r"^(?:appellate body reports?|panel reports?)[,\s]+", re.IGNORECASE)
_DS_RE = re.compile(r"(?<![A-Za-z0-9])DS\s?(\d{1,3})(?!\d)", re.IGNORECASE)
_AREA_SPLIT_RE = re.compile(r"[|;,/]")


def clean_text(text: str) -> str:
    """Unescape HTML entities and collapse whitespace (keeps original dashes)."""
    text = html.unescape(text or "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def ascii_dash(text: str) -> str:
    """'US – Stainless Steel (Mexico)' -> 'US - Stainless Steel (Mexico)'.

    Word-internal hyphens ('Anti-Dumping', 'Anti\u2011Dumping') stay unspaced.
    """
    text = _HYPHENS_RE.sub("-", clean_text(text))
    return _SEPARATOR_RE.sub(" - ", text).strip()


def normalize_key(text: str) -> str:
    """Matching key: ASCII dashes, lowercase, no outer punctuation."""
    key = ascii_dash(text).lower()
    key = key.replace("\u2019", "'").replace("\u2018", "'")
    return key.strip(" ,.;:*")


def ds_number_of(text: str) -> str:
    """Extract 'DS344' from 'DS344', 'WT/DS344/AB/R', 'ds 344' ... or ''."""
    m = _DS_RE.search(text or "")
    return f"DS{int(m.group(1))}" if m else ""


def _areas(value: str) -> set[str]:
    return {part.strip().upper() for part in _AREA_SPLIT_RE.split(value or "") if part.strip()}


@dataclass
class CaseLookup:
    """Case resolver backed by the case dictionary and WTO case metadata."""

    alias_to_ids: dict[str, set[str]] = field(default_factory=dict)
    id_to_short: dict[str, str] = field(default_factory=dict)
    case_areas: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        path: Path = CASE_DICTIONARY_PATH,
        metadata_path: Path = CASE_METADATA_PATH,
    ) -> "CaseLookup":
        lookup = cls()
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                case_id = row["case_id"].strip()
                lookup.id_to_short[case_id] = row.get("case_short", "").strip()

                # Index case_short as well as aliases. Some short names recur
                # across distinct DS cases; keeping a set prevents first-row wins.
                values = [row.get("case_short", ""), *row.get("aliases", "").split("|")]
                for alias in values:
                    key = normalize_key(alias)
                    if key:
                        lookup.alias_to_ids.setdefault(key, set()).add(case_id)

        if metadata_path.exists():
            with open(metadata_path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    case_id = row.get("case_id", "").strip()
                    if case_id:
                        lookup.case_areas[case_id] = _areas(row.get("agreement_area", ""))
        return lookup

    def _context_areas(self, context: dict | None) -> set[str]:
        if not context:
            return set()
        return _areas(str(context.get("agreement_area", "")))

    def _choose(self, candidates: set[str], context: dict | None) -> tuple[str, str]:
        candidates = {case_id for case_id in candidates if case_id in self.id_to_short}
        if len(candidates) == 1:
            case_id = next(iter(candidates))
            return case_id, self.id_to_short[case_id]
        if not candidates:
            return "", ""

        citing_areas = self._context_areas(context)
        # Use agreement area only when every candidate has metadata. Unknown
        # metadata must not be treated as evidence against that candidate.
        if citing_areas and all(self.case_areas.get(case_id) for case_id in candidates):
            matching = {
                case_id for case_id in candidates
                if citing_areas & self.case_areas.get(case_id, set())
            }
            if len(matching) == 1:
                case_id = next(iter(matching))
                return case_id, self.id_to_short[case_id]

        # Ambiguous titles are deliberately left unresolved; the caller can
        # retain cited_raw and flag the row for contextual/manual review.
        return "", ""

    def _fuzzy_candidates(self, key: str) -> set[str]:
        """Find near-match aliases using the documented 0.85 threshold."""
        words = key.split()
        if not words:
            return set()

        best_score = 0.0
        candidates: set[str] = set()
        for alias, case_ids in self.alias_to_ids.items():
            alias_words = alias.split()
            if len(alias) < 8 or len(alias_words) < 2:
                continue

            # Compare the full input and similarly sized word windows. Windows
            # let the matcher handle report-title wrappers around a misspelled
            # case name without making short common words strong candidates.
            phrases = [key]
            sizes = {max(1, len(alias_words) - 1), len(alias_words), len(alias_words) + 1}
            for size in sizes:
                if size > len(words):
                    continue
                phrases.extend(" ".join(words[i:i + size]) for i in range(len(words) - size + 1))

            scored = [
                (SequenceMatcher(None, alias, phrase, autojunk=False).ratio(), phrase)
                for phrase in phrases
            ]
            score, best_phrase = max(scored, key=lambda item: item[0])
            if score < FUZZY_THRESHOLD:
                continue
            # Guard against boilerplate matches ("measures affecting the
            # importation of ..."): a fuzzy match only stands when the
            # candidate shares the alias's leading token (party / country) with
            # the matched phrase, or when the alias appears in that phrase.
            if alias.split()[0] != best_phrase.split()[0] and alias not in best_phrase:
                continue
            if score > best_score + 1e-12:
                best_score = score
                candidates = set(case_ids)
            elif abs(score - best_score) <= 1e-12:
                candidates.update(case_ids)
        return candidates

    def resolve(self, cited_raw: str, context: dict | None = None) -> tuple[str, str]:
        """Return ``(cited_case_id, cited_case_short)`` or ('', '') if unknown.

        ``context`` may be an annotation record; its agreement_area is used only
        to resolve an otherwise ambiguous title when exactly one candidate has
        matching, known WTO agreement metadata. An explicit DS number in
        ``cited_raw`` always takes precedence over the case title.
        """
        raw = cited_raw or ""
        ds = ds_number_of(raw)
        if ds and ds in self.id_to_short:
            return ds, self.id_to_short[ds]

        key = normalize_key(raw)
        spaced = _LEADING_HYPHEN_RE.sub(r"\1 - ", key, count=1)
        # Report-title wrappers ("Appellate Body Report, ...") are not part of
        # the case name and only get in the way of alias and prefix matching.
        stripped = normalize_key(_WRAPPER_RE.sub("", raw))
        stripped = _LEADING_HYPHEN_RE.sub(r"\1 - ", stripped, count=1)
        for candidate_key in (key, spaced, stripped):
            candidates = self.alias_to_ids.get(candidate_key)
            if candidates:
                return self._choose(set(candidates), context)

        # A citation may be embedded in a report-title phrase. Prefer the
        # longest contained alias, but preserve every DS sharing that alias.
        for candidate_key in (spaced, stripped):
            contained = [(len(alias), ids) for alias, ids in self.alias_to_ids.items() if alias in candidate_key]
            if contained:
                longest = max(length for length, _ in contained)
                candidates = set().union(*(ids for length, ids in contained if length == longest))
                return self._choose(candidates, context)

        # Citation strings are often truncated report titles ("... the
        # Importation of Milk" for Canada - Dairy). Accept an unambiguous alias
        # that extends the span before falling back to fuzzy matching, which is
        # where boilerplate titles used to hijack the lookup.
        for candidate_key in (stripped, spaced):
            if len(candidate_key) < 16:
                continue
            prefixed = [
                (len(alias), ids) for alias, ids in self.alias_to_ids.items()
                if alias.startswith(candidate_key) and len(alias) > len(candidate_key)
            ]
            if prefixed:
                shortest = min(length for length, _ in prefixed)
                candidates = set().union(*(ids for length, ids in prefixed if length == shortest))
                resolved = self._choose(candidates, context)
                if resolved[0]:
                    return resolved

        fuzzy = self._fuzzy_candidates(stripped)
        if fuzzy:
            return self._choose(fuzzy, context)
        return "", ""


def load_case_metadata(path: Path = CASE_METADATA_PATH) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}
