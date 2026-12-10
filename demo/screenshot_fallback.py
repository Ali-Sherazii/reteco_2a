"""Fallback screenshots of the three preloaded cases, taken from the running demo with Playwright.

    python demo/run_offline.py &           # or demo/app.py; the demo must be running
    python demo/screenshot_fallback.py     # -> demo/fallback/case1.png ... case3.png, cases.json

Playwright drives the installed Microsoft Edge (channel "msedge"; use --channel chrome for
Chrome), so no browser is downloaded. Every request that leaves 127.0.0.1 is blocked and listed
in cases.json. For each case the script selects it, waits for the ranking, the scores and the
feature contributions, and saves one full-page screenshot showing the input (question, history,
novelty), both rankings with gold marks, and the nDCG@10 of both systems. It also checks that the
page shows the turn and the Drift-PR nDCG@10 of results/errors/examples.json.
"""
import argparse
import json
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
URL = "http://127.0.0.1:7860"
KEYS = ["success", "history_drift_demo", "plausible_unjudged"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="msedge")
    a = ap.parse_args()
    ex = json.loads((ROOT / "results" / "errors" / "examples.json").read_text(encoding="utf-8"))["examples"]
    blocked, out = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=a.channel)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)

        def route(r):
            if re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?/", r.request.url):
                return r.continue_()
            blocked.append(r.request.url)
            return r.abort()

        page.route("**/*", route)
        for i, key in enumerate(KEYS, 1):
            e = ex[key]
            page.goto(URL, wait_until="load")     # Gradio keeps a connection open, so no "networkidle"
            radios = page.get_by_role("radio")
            radios.first.wait_for(timeout=60_000)
            labels = [radios.nth(j).evaluate("n => n.closest('label') ? n.closest('label').innerText : n.value")
                      for j in range(radios.count())]
            j = next(j for j, t in enumerate(labels) if f"turn {e['turn']}" in t and e["domain"].lower() in t.lower())
            radios.nth(j).check()
            page.get_by_text(f"{e['raw_qid']} (turn {e['turn']})").wait_for(timeout=180_000)
            page.get_by_text("Contributions (sorted by size)").wait_for(timeout=60_000)
            page.wait_for_timeout(1500)
            text = page.inner_text("body")
            m = re.search(r"Drift-PR (\d\.\d{3}) · BM25 \+ history (\d\.\d{3})", text)
            shown = float(m.group(1)) if m else None
            want = round(e["ndcg10"]["S7_drift_pr_seed42"], 3)
            path = HERE / "fallback" / f"case{i}.png"
            page.screenshot(path=str(path), full_page=True)
            out.append({"file": f"demo/fallback/{path.name}", "case": labels[j], "qid": e["qid"],
                        "drift_pr_ndcg10_shown": shown, "drift_pr_ndcg10_examples_json": want,
                        "bm25_history_ndcg10_shown": float(m.group(2)) if m else None,
                        "matches_table6_and_slides": shown == want})
            print(f"case{i}: {labels[j]} | nDCG@10 shown {shown}, examples.json {want}")
        browser.close()
    (HERE / "fallback" / "cases.json").write_text(json.dumps(
        {"cases": out, "blocked_external_requests": sorted(set(blocked))}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print("blocked external requests:", sorted(set(blocked)))
    if not all(c["matches_table6_and_slides"] for c in out):
        raise SystemExit("a case does not match results/errors/examples.json")


if __name__ == "__main__":
    main()
