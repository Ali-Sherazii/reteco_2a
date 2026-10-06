"""Build a tiny stand-in for the RETECO release from the official sample package.

ONLY for testing the code paths. The sample has 5 temporal queries and 4
conversations, so the same records are placed in both train and dev, and each
domain corpus is padded with synthetic distractor passages (sentences from the
sample shuffled together, with random years) so that retrieval is non-trivial.
Numbers produced on this release mean nothing.
"""
import argparse
import json
import os
import random
import re

ap = argparse.ArgumentParser()
ap.add_argument("--sample", required=True, help="RETECO docs/sample_data dir")
ap.add_argument("--out", required=True)
ap.add_argument("--n-distract", type=int, default=400)
args = ap.parse_args()
rng = random.Random(7)


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


t1 = os.path.join(args.sample, "track1_tempo")
t2 = os.path.join(args.sample, "track2_recor")
docs1 = rj(os.path.join(t1, "documents.jsonl"))
docs2 = rj(os.path.join(t2, "documents.jsonl"))
ex1 = rj(os.path.join(t1, "examples.jsonl"))
convs = rj(os.path.join(t2, "benchmark.jsonl"))

sents = []
for d in docs1 + docs2:
    sents += [s for s in re.split(r"(?<=[.!?])\s+", d["content"]) if len(s.split()) > 5]


def distractor():
    s = rng.sample(sents, k=min(len(sents), rng.randint(2, 5)))
    if rng.random() < 0.5:
        s.append(f"This was reported in {rng.randint(1700, 2025)}.")
    return " ".join(s)


# Track 1
for ex in ex1:
    dom = ex["gold_ids"][0].split("/")[0]
    d = os.path.join(args.out, "track1_tempo", dom)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "documents.jsonl"), "w") as f:
        for doc in docs1:
            f.write(json.dumps({"id": doc.get("id", doc.get("doc_id")), "content": doc["content"]}) + "\n")
        for i in range(args.n_distract):
            f.write(json.dumps({"id": f"{dom}/distract_{i}.txt", "content": distractor()}) + "\n")
    g = ex["gold_ids"]
    half = max(1, len(g) // 2)
    steps = [
        {"step_id": f"{ex['id']}_step1", "step": 1,
         "step_instruction": "Retrieve background on the earlier period.", "gold_ids": g[:half]},
        {"step_id": f"{ex['id']}_step2", "step": 2,
         "step_instruction": "Retrieve evidence about the later change.", "gold_ids": g[half:] or g[:1]},
    ]
    for sp in ("train", "dev"):
        with open(os.path.join(d, f"examples_{sp}.jsonl"), "w") as f:
            f.write(json.dumps(ex) + "\n")
        with open(os.path.join(d, f"steps_{sp}.jsonl"), "w") as f:
            f.write(json.dumps({"id": ex["id"], "query": ex["query"], "steps": steps}) + "\n")
        with open(os.path.join(d, f"qrels_{sp}.txt"), "w") as f:
            for x in g:
                f.write(f"{ex['id']}\t0\t{x}\t1\n")
        with open(os.path.join(d, f"qrels_steps_{sp}.txt"), "w") as f:
            for st in steps:
                for x in st["gold_ids"]:
                    f.write(f"{st['step_id']}\t0\t{x}\t1\n")

# Track 2
for c in convs:
    dom = c["task"]
    d = os.path.join(args.out, "track2_recor", dom)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "documents.jsonl"), "w") as f:
        for doc in docs2:
            f.write(json.dumps({"doc_id": doc.get("id", doc.get("doc_id")), "content": doc["content"]}) + "\n")
        for i in range(args.n_distract):
            f.write(json.dumps({"doc_id": f"{dom}_distract_{i}", "content": distractor()}) + "\n")
    for sp in ("train", "dev"):
        json.dump([c], open(os.path.join(d, f"benchmark_{sp}.json"), "w"), indent=1)
        with open(os.path.join(d, f"qrels_{sp}.txt"), "w") as f:
            for t in c["turns"]:
                for x in t["gold_doc_ids"]:
                    f.write(f"{c['id']}_turn_{t['turn_id']}\t0\t{x}\t1\n")
print("mini release written to", args.out)