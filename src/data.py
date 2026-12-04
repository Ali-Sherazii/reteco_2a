"""Loaders for the RETECO SemEval-2027 release layout (data v1.1).

Layout (from the official DATASET_CARD):

    reteco_data/
      track1_tempo/<domain>/documents.jsonl        {id, content}
                           examples_{split}.jsonl  {id, query, gold_ids, gold_answers}
                           steps_{split}.jsonl     {id, query, steps:[{step_id, step, step_instruction, gold_ids}]}
                           guidance_{split}.jsonl  temporal metadata (optional)
                           qrels_{split}.txt, qrels_steps_{split}.txt
      track2_recor/<domain>/documents.jsonl        {doc_id, content}
                           benchmark_{split}.json  list of conversations
                           qrels_{split}.txt

Query construction mirrors the official baseline (starter_kit/official_baseline.py):
  1a  examples['query']
  1b  f"{query}\n\nStep: {step_instruction}"
  2a  turn['query']                       (current turn only)
  2a+ turn['query'] + "\n\nConversation History:\n" + history
Topic ids: 1a `id`; 1b `step_id`; 2a `<conv_id>_turn_<turn_id>`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

NO_HISTORY = "No previous conversation."


# --------------------------------------------------------------------- io ---
def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def iter_jsonl(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def read_qrels(path: str) -> Dict[str, Dict[str, int]]:
    """TREC qrels: `qid 0 docid rel` (tab or space separated)."""
    qrels: Dict[str, Dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            parts = ln.split()
            if len(parts) < 4:
                continue
            qid, _, did, rel = parts[:4]
            qrels.setdefault(qid, {})[did] = int(rel)
    return qrels


def write_run(path: str, run: Dict[str, Dict[str, float]], tag: str = "run",
              top_k: int = 1000) -> None:
    """TREC run format: `qid Q0 docid rank score tag`."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for qid in run:
            ranked = sorted(run[qid].items(), key=lambda x: (-x[1], x[0]))[:top_k]
            for r, (did, s) in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {did} {r} {s:.9g} {tag}\n")


def write_ranked_run(path: str, run: Dict[str, List[str]], tag: str, k: int = 100) -> None:
    """TREC run from best-first ID lists. Repeated IDs are dropped, at most k are kept, and the
    score is k + 1 - rank, so scores strictly decrease and any evaluator reproduces our order
    (no tie-breaking by document ID). LF line endings on every platform."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for qid, docs in run.items():
            seen = set()
            ranked = [d for d in docs if not (d in seen or seen.add(d))][:k]
            for r, did in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {did} {r} {k + 1 - r} {tag}\n")


def read_run(path: str) -> Dict[str, Dict[str, float]]:
    run: Dict[str, Dict[str, float]] = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 6:
                run.setdefault(p[0], {})[p[2]] = float(p[4])
    return run


# ----------------------------------------------------------------- corpus ---
def load_documents(path: str, normalize: bool = True) -> tuple[Dict[str, str], int]:
    """{doc_id: text} in file order, and the number of passages whose lower-cased,
    whitespace-normalised text repeats an earlier passage. Duplicate IDs are an error.
    Physical JSONL lines are read (str.splitlines would also split on U+2028)."""
    import hashlib
    docs: Dict[str, str] = {}
    seen, duplicate_texts = set(), 0
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            r = json.loads(line)
            raw_id = r.get("id", r.get("doc_id"))
            if raw_id is None:
                raise ValueError("Document has neither id nor doc_id")
            did = str(raw_id)
            if did in docs:
                raise ValueError(f"Duplicate document ID: {did}")
            text = r.get("content", r.get("text", "")) or ""
            norm = " ".join(text.split())
            docs[did] = norm if normalize else text
            sig = hashlib.sha256(norm.lower().encode()).hexdigest()
            duplicate_texts += sig in seen
            seen.add(sig)
    return docs, duplicate_texts


def load_corpus(domain_dir: str) -> tuple[list[str], list[str]]:
    """Return (doc_ids, texts) with the raw passage text. Track 1 uses `id`, Track 2 `doc_id`."""
    docs, _ = load_documents(os.path.join(domain_dir, "documents.jsonl"), normalize=False)
    return list(docs), list(docs.values())


def read_qrels_positive(path: str) -> Dict[str, Dict[str, int]]:
    """Official qrels file, positive judgements only."""
    return {q: {d: r for d, r in g.items() if r > 0} for q, g in read_qrels(path).items()
            if any(r > 0 for r in g.values())}


def load_turns(data_root: str, domain: str, split: str):
    """Every turn of every Track 2 conversation, including turns without gold, because the
    previous-ranking prior and the previous-question features follow the whole conversation.

    Returns (rows, qrels). qid is "<domain>|<conv>_turn_<t>" (raw ids repeat across domains);
    raw_qid is the official topic id. Gold comes from the official qrels file; a turn absent
    from it falls back to its gold_doc_ids. The current turn's answer is not loaded.
    """
    ddir = domain_dir(data_root, 2, domain)
    qrels = {f"{domain}|{q}": g for q, g in read_qrels_positive(os.path.join(ddir, f"qrels_{split}.txt")).items()}
    with open(os.path.join(ddir, f"benchmark_{split}.json"), encoding="utf-8") as f:
        convs = json.load(f)
    rows = []
    for c in convs:
        cid = str(c.get("id"))
        for t in c.get("turns", []):
            tid = int(t.get("turn_id"))
            raw = f"{cid}_turn_{tid}"
            qid = f"{domain}|{raw}"
            gold = [str(g) for g in t.get("gold_doc_ids", []) or []]
            h = t.get("conversation_history")
            rows.append(dict(track="t2", split=split, domain=domain, qid=qid, raw_qid=raw,
                             query=t.get("query", ""), history=h if isinstance(h, str) else "" if h is None else str(h),
                             turn_id=tid, conv_id=cid, gold_ids=gold))
            if qid not in qrels and gold:
                qrels[qid] = {g: 1 for g in gold}
    return rows, qrels


def list_domains(data_root: str, track: int) -> List[str]:
    sub = "track1_tempo" if track == 1 else "track2_recor"
    root = os.path.join(data_root, sub)
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)))


def domain_dir(data_root: str, track: int, domain: str) -> str:
    sub = "track1_tempo" if track == 1 else "track2_recor"
    return os.path.join(data_root, sub, domain)


# ----------------------------------------------------------------- topics ---
@dataclass
class Topic:
    """One retrieval topic (a 1a query, a 1b step, or a 2a target turn)."""
    qid: str
    domain: str
    query: str                      # text as given (current turn / full query)
    gold: Dict[str, int]
    history: str = ""               # Track 2 only
    turn_id: int = 0                # Track 2 only
    conv_id: str = ""               # Track 2 only
    step_instruction: str = ""      # Track 1b only
    prev_queries: List[str] = field(default_factory=list)  # Track 2: earlier user turns
    extra: dict = field(default_factory=dict)

    def text(self, mode: str = "current", max_hist_chars: Optional[int] = None) -> str:
        """Query string fed to a retriever.

        modes: current | history (official +Hist) | prev_queries (user turns only)
               step (1b official Query+Step)
        """
        if mode == "step":
            return f"{self.query}\n\nStep: {self.step_instruction}"
        if mode == "history" and self.history and self.history != NO_HISTORY:
            h = self.history
            if max_hist_chars:
                h = h[-max_hist_chars:]
            return f"{self.query}\n\nConversation History:\n{h}"
        if mode == "prev_queries" and self.prev_queries:
            return self.query + "\n\n" + "\n".join(self.prev_queries)
        return self.query


def load_topics(data_root: str, track: int, domain: str, split: str,
                level: str = "query") -> List[Topic]:
    """level: 'query' (1a or 2a) or 'step' (1b)."""
    ddir = domain_dir(data_root, track, domain)
    topics: List[Topic] = []
    if track == 1 and level == "query":
        for r in read_jsonl(os.path.join(ddir, f"examples_{split}.jsonl")):
            topics.append(Topic(qid=str(r["id"]), domain=domain, query=r["query"],
                                gold={g: 1 for g in r.get("gold_ids", [])},
                                extra={"gold_answers": r.get("gold_answers", [])}))
    elif track == 1 and level == "step":
        for r in read_jsonl(os.path.join(ddir, f"steps_{split}.jsonl")):
            for st in r.get("steps", []):
                topics.append(Topic(qid=str(st["step_id"]), domain=domain,
                                    query=r["query"],
                                    step_instruction=st.get("step_instruction", ""),
                                    gold={g: 1 for g in st.get("gold_ids", [])},
                                    extra={"parent": r["id"], "step": st.get("step")}))
    elif track == 2:
        with open(os.path.join(ddir, f"benchmark_{split}.json"), encoding="utf-8") as f:
            convs = json.load(f)
        for c in convs:
            prev: List[str] = []
            for t in c["turns"]:
                gold = t.get("gold_doc_ids") or t.get("supporting_doc_ids") or []
                qid = f"{c['id']}_turn_{t['turn_id']}"
                if gold:  # upstream skips turns with no gold
                    topics.append(Topic(
                        qid=qid, domain=domain, query=t["query"],
                        gold={g: 1 for g in gold},
                        history=t.get("conversation_history", "") or "",
                        turn_id=int(t["turn_id"]), conv_id=str(c["id"]),
                        prev_queries=list(prev),
                        extra={"answer": t.get("answer", ""),
                               "n_turns": len(c["turns"]),
                               "source": (c.get("metadata") or {}).get("source", "")}))
                prev.append(t["query"])
    else:
        raise ValueError(f"bad track/level {track}/{level}")
    return topics


def restrict_gold_to_corpus(topics: List[Topic], corpus_ids: set) -> List[Topic]:
    """Drop judgments for docs absent from the corpus (same as official scorer)."""
    out = []
    for t in topics:
        g = {d: r for d, r in t.gold.items() if d in corpus_ids}
        if g:
            t.gold = g
            out.append(t)
    return out


def qrels_from_topics(topics: List[Topic]) -> Dict[str, Dict[str, int]]:
    return {t.qid: dict(t.gold) for t in topics}