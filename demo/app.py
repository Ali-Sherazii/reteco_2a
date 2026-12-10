"""Drift-PR demo (Gradio, CPU only, runs offline).

    python demo/app.py            # then open http://127.0.0.1:7860

Uses the SAVED Drift-PR checkpoint (checkpoints/S7_drift_pr/seed42.json) and a BM25 index cached
under demo/cache; nothing is trained at demo time. Needs the RETECO data in work/reteco_data
(see README). No credentials and no external services.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no calls home: the demo runs offline

import gradio as gr  # noqa: E402

from core import CASES, DOMAINS, conversations, explain  # noqa: E402

BANNER = ("**Saved checkpoint, not live training.** Drift-PR (seed 42) re-ranks the union of BM25 current-question "
          "and BM25 full-history candidates; ✔ marks a judged gold passage. Development split of RETECO v1.1.")


def short(t, n=220):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


def table(items):
    return [[it["rank"], "✔" if it["gold"] else "", it["id"], short(it["text"])] for it in items]


def run(dom, conv, turn):
    e = explain(dom, f"{dom}|{conv}_turn_{int(turn)}")
    hist = e["history"] or "(first turn: no history)"
    head = (f"### {e['raw_qid']} (turn {e['turn']})\n**Question:** {e['question']}\n\n"
            f"**Lexical novelty ν:** {e['novelty']:.2f} &nbsp; **nDCG@10:** Drift-PR {e['ndcg10']['drift_pr']:.3f} · "
            f"BM25 + history {e['ndcg10']['bm25_history']:.3f} &nbsp; **gold in candidates:** "
            f"{e['gold_in_candidates']} of {len(e['gold'])} ({e['candidates']} candidates)")
    choices = [f"{it['rank']}. {it['id']}" for it in e["drift_pr"]]
    return (head, short(hist, 1500), table(e["drift_pr"]), table(e["bm25_history"]),
            gr.update(choices=choices, value=choices[0]), e)


def contributions(choice, e):
    if not e or not choice:
        return []
    it = e["drift_pr"][int(choice.split(".")[0]) - 1]
    rows = sorted(it["contrib"].items(), key=lambda kv: -abs(kv[1]))
    return [[f, round(v, 3)] for f, v in rows]


def load_case(name):
    """Set domain, conversation and turn together, each with its full list of choices."""
    dom, qid = CASES[name]
    conv, turn = qid.split("|")[1].rsplit("_turn_", 1)
    convs = conversations(dom)
    return (gr.update(value=dom), gr.update(choices=sorted(convs), value=conv),
            gr.update(choices=convs[conv], value=int(turn)))


def conv_changed(dom):
    convs = conversations(dom)
    cs = sorted(convs)
    return gr.update(choices=cs, value=cs[0]), gr.update(choices=convs[cs[0]], value=convs[cs[0]][0])


def turn_choices(dom, conv):
    ts = conversations(dom).get(conv, [1])
    return gr.update(choices=ts, value=ts[0])


with gr.Blocks(title="Drift-PR demo") as app:
    gr.Markdown("# Drift-PR: conversational passage ranking demo\n" + BANNER)
    with gr.Row():
        case = gr.Radio(list(CASES), label="Preloaded case")
    with gr.Row():
        convs0 = conversations(DOMAINS[0])
        c0 = sorted(convs0)[0]
        dom = gr.Dropdown(list(DOMAINS), value=DOMAINS[0], label="Domain")
        conv = gr.Dropdown(sorted(convs0), value=c0, label="Conversation")
        turn = gr.Dropdown(convs0[c0], value=convs0[c0][0], label="Turn")
        go = gr.Button("Rank", variant="primary")
    head = gr.Markdown()
    hist = gr.Textbox(label="Supplied history (earlier questions and answers)", lines=5)
    with gr.Row():
        t1 = gr.Dataframe(headers=["rank", "gold", "passage id", "text"], label="Drift-PR top 10", wrap=True)
        t2 = gr.Dataframe(headers=["rank", "gold", "passage id", "text"], label="BM25 + history top 10", wrap=True)
    pick = gr.Dropdown(label="Explain a Drift-PR passage: per-feature contribution w·z")
    contrib = gr.Dataframe(headers=["feature", "contribution"], label="Contributions (sorted by size)")
    state = gr.State()
    # .input fires only on a user's own choice, so loading a case does not reset conversation and turn
    dom.input(conv_changed, dom, [conv, turn])
    conv.input(turn_choices, [dom, conv], turn)
    case.change(load_case, case, [dom, conv, turn]).then(run, [dom, conv, turn], [head, hist, t1, t2, pick, state])
    go.click(run, [dom, conv, turn], [head, hist, t1, t2, pick, state])
    pick.change(contributions, [pick, state], contrib)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", share=False)
