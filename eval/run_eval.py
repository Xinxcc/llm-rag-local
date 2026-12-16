"""Offline evaluation of a running RAG API. Standard library only, so it runs anywhere.

    python eval/run_eval.py --url http://localhost:8000 --questions eval/questions.jsonl

questions.jsonl, one JSON object per line:
  {"question": "...", "expected_source": "hr/leave.md"}          answerable: the source must be retrieved
  {"question": "...", "expected_source": null}                    unanswerable: the API should decline
  optional: "access_group" (default "internal"), "must_contain": ["30"] (words the answer must include)

Metrics:
  hit rate      share of answerable questions whose expected source is among the citations (retrieval recall@k)
  MRR           mean reciprocal rank of that source
  cited         share of answers that reference evidence like [1]
  keyword match share of questions whose answer contains every must_contain word
  declined      share of unanswerable questions the API declined to answer
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request

DECLINE = "cannot confirm"


def ask(url, key, q):
    body = json.dumps({"query": q["question"], "access_group": q.get("access_group", "internal")}).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/query", data=body, headers={"content-type": "application/json", "x-api-key": key})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)
    data["_latency_ms"] = (time.perf_counter() - t0) * 1000
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--key", default=os.getenv("RAG_API_KEY", ""))
    ap.add_argument("--min-hit-rate", type=float, default=0.0, help="exit 1 below this (use as a release gate)")
    ap.add_argument("--out", default=None, help="write a markdown report here")
    a = ap.parse_args()

    qs = [json.loads(line) for line in open(a.questions, encoding="utf-8") if line.strip()]
    rows, ranks, cited, kw, declined, lat = [], [], [], [], [], []
    for q in qs:
        r = ask(a.url, a.key, q)
        sources = [c["source"] for c in r["citations"]]
        answer = r["answer"]
        lat.append(r["_latency_ms"])
        exp = q.get("expected_source")
        if exp:
            rank = sources.index(exp) + 1 if exp in sources else None
            ranks.append(rank)
            cited.append(bool(re.search(r"\[\d+\]", answer)))
            outcome = f"rank {rank}" if rank else "MISS"
        else:
            ok = DECLINE in answer.lower()
            declined.append(ok)
            outcome = "declined" if ok else "ANSWERED"
        if q.get("must_contain"):
            kw.append(all(w.lower() in answer.lower() for w in q["must_contain"]))
        rows.append((q["question"], exp or "(none)", outcome, round(r["_latency_ms"])))

    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"
    hit_rate = sum(r is not None for r in ranks) / len(ranks) if ranks else 0.0
    mrr = statistics.mean(1 / r if r else 0 for r in ranks) if ranks else 0.0
    p95 = sorted(lat)[max(0, int(round(0.95 * len(lat))) - 1)] if lat else 0
    summary = [
        ("questions", str(len(qs))),
        ("hit rate (recall@k)", f"{100 * hit_rate:.0f}%"),
        ("MRR", f"{mrr:.2f}"),
        ("answers with citations", pct(cited)),
        ("keyword match", pct(kw)),
        ("unanswerable declined", pct(declined)),
        ("latency p50 / p95", f"{statistics.median(lat):.0f} / {p95:.0f} ms" if lat else "n/a"),
    ]
    md = ["| metric | value |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in summary]
    md += ["", "| question | expected source | result | ms |", "| --- | --- | --- | --- |"]
    md += [f"| {q} | {e} | {o} | {ms} |" for q, e, o, ms in rows]
    report = "\n".join(md)
    print(report)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
    if hit_rate < a.min_hit_rate:
        print(f"hit rate {hit_rate:.2f} below gate {a.min_hit_rate}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
