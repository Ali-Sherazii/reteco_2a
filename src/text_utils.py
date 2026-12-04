"""Text cleaning, tokenisation and task-specific cue extraction.

Kept dependency-light on purpose: the tokenizer approximates Lucene's
EnglishAnalyzer (lowercase, English stop words, Porter stemming), which is what
the official BM25 baseline uses through pyserini.
"""
from __future__ import annotations

import html
import re
from functools import lru_cache
from typing import Iterable, List, Set

try:
    from nltk.stem import PorterStemmer
    _stem = PorterStemmer().stem
except Exception:  # nltk missing: fall back to a crude suffix stripper
    def _stem(w: str) -> str:
        for suf in ("ingly", "edly", "ing", "ed", "ies", "es", "s", "ly"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                return w[: -len(suf)]
        return w

# Lucene's default English stop set plus a few function words common in queries.
STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will",
    "with", "i", "me", "my", "we", "our", "you", "your", "he", "she", "his",
    "her", "its", "them", "what", "which", "who", "whom", "how", "why", "when",
    "where", "do", "does", "did", "can", "could", "would", "should", "have",
    "has", "had", "been", "being", "so", "than", "too", "very", "just", "about",
    "any", "some", "all", "also", "from", "were", "am", "those", "up", "out",
}

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def strip_html(text: str) -> str:
    """Remove HTML tags and URLs, unescape entities (Track 1 queries are raw
    StackExchange post bodies with <p>, <a href=...>, &amp; etc.)."""
    t = html.unescape(text or "")
    t = _URL_RE.sub(" ", t)
    t = _TAG_RE.sub(" ", t)
    return _WS_RE.sub(" ", t).strip()


def has_html(text: str) -> bool:
    return bool(_TAG_RE.search(text or ""))


def has_url(text: str) -> bool:
    return bool(_URL_RE.search(text or ""))


@lru_cache(maxsize=2_000_000)
def stem(w: str) -> str:
    return _stem(w)


def raw_tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def analyze(text: str) -> List[str]:
    """Lucene-like analysis: lowercase -> stop-word removal -> Porter stem."""
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS and len(t) > 1]


# Assignment 2 analyser: Lucene's 33-word English stop list only, plain [a-z0-9]+ tokens,
# single letters dropped but single digits kept. Drift-PR features and the A2 pilot use it.
LUCENE_STOP = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split())
_TOKEN_RE_A2 = re.compile(r"[a-z0-9]+")


def raw_tokens_a2(text: str) -> List[str]:
    return _TOKEN_RE_A2.findall((text or "").lower())


def analyze_a2(text: str) -> List[str]:
    return [stem(t) for t in raw_tokens_a2(text)
            if t not in LUCENE_STOP and not (len(t) == 1 and not t.isdigit())]


ANALYZERS = {"a1": analyze, "a2": analyze_a2}

# A2 pronoun/demonstrative cue (a noisy word list, not a coreference detector).
PRONOUNS = frozenset(
    "it its they them their theirs this that these those he him his she her hers "
    "there here such".split())


def content_set(text: str) -> Set[str]:
    return set(analyze(text))


def overlap_ratio(query_terms: Set[str], doc_terms: Set[str]) -> float:
    """Fraction of the query's content terms that appear in the document."""
    if not query_terms:
        return 0.0
    return len(query_terms & doc_terms) / len(query_terms)


# ------------------------------------------------------------ temporal cues -
# Years 1500-2049. Excludes numbers that are clearly quantities: preceded by ~ $ £ € # or a
# digit/decimal point, followed by %, a digit, or a unit/currency word (e.g. "~2000 to ~3000",
# "1500 MB", "2000 users").
_YEAR_RE = re.compile(r"(?<![\d.,$~£€#])(1[5-9]\d{2}|20[0-4]\d)(?![\d%])"
                      r"(?!\s*(?:to\s*~|x\b|kb|mb|gb|tb|km|kg|ms|users|people|btc|usd|eur|\$))", re.I)
_DECADE_RE = re.compile(r"\b(1[5-9]\d0|20[0-4]0)'?s\b|\b'\d0s\b", re.I)
_CENTURY_RE = re.compile(r"\b(\d{1,2})(st|nd|rd|th)[- ]century\b", re.I)
_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b\.?"
    r"(?=\s+\d)", re.I)
TEMPORAL_SIGNALS = {
    "before", "after", "since", "until", "during", "when", "while", "recently",
    "currently", "nowadays", "today", "now", "historically", "previously",
    "formerly", "originally", "ago", "later", "earlier", "modern", "ancient",
    "medieval", "century", "decade", "era", "period", "year", "years", "trend",
    "evolution", "evolved", "change", "changed", "changes", "history", "past",
    "future", "still", "anymore", "former", "latest", "new", "old", "timeline",
}


def years(text: str) -> List[int]:
    return [int(y) for y in _YEAR_RE.findall(text or "")]


def year_set(text: str) -> Set[int]:
    return set(years(text))


def temporal_profile(text: str) -> dict:
    t = text or ""
    toks = raw_tokens(t)
    ys = years(t)
    return {
        "n_years": len(ys),
        "has_year": int(bool(ys)),
        "has_decade": int(bool(_DECADE_RE.search(t))),
        "has_century": int(bool(_CENTURY_RE.search(t))),
        "has_month_date": int(bool(_MONTH_RE.search(t))),
        "n_signal_words": sum(1 for w in toks if w in TEMPORAL_SIGNALS),
        "min_year": min(ys) if ys else None,
        "max_year": max(ys) if ys else None,
    }


def year_match(q_years: Set[int], d_years: Set[int], window: int = 0) -> int:
    """1 if any document year is within `window` years of a query year."""
    if not q_years or not d_years:
        return 0
    if window == 0:
        return int(bool(q_years & d_years))
    return int(any(abs(a - b) <= window for a in q_years for b in d_years))


def min_year_gap(q_years: Set[int], d_years: Set[int], cap: int = 200) -> int:
    if not q_years or not d_years:
        return cap
    return min(cap, min(abs(a - b) for a in q_years for b in d_years))


# ----------------------------------------------------------- discourse cues -
ANAPHORA = {"it", "its", "they", "them", "their", "this", "that", "these",
            "those", "he", "she", "him", "her", "his", "such", "same", "there",
            "one", "ones", "former", "latter"}
ELLIPSIS_OPENERS = ("what about", "how about", "and ", "also", "then", "so ",
                    "but ", "wait", "okay", "ok ", "what if", "is that",
                    "does that", "do they", "did they", "in that case",
                    "follow up", "following up", "going back")


def discourse_profile(query: str) -> dict:
    q = (query or "").strip().lower()
    toks = raw_tokens(q)
    n_ana = sum(1 for w in toks if w in ANAPHORA)
    return {
        "n_anaphora": n_ana,
        "has_anaphora": int(n_ana > 0),
        "ellipsis_opener": int(q.startswith(ELLIPSIS_OPENERS)),
        "n_tokens": len(toks),
    }


def truncate_words(text: str, n: int) -> str:
    w = (text or "").split()
    return " ".join(w[:n])


def batched(xs: list, n: int) -> Iterable[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]