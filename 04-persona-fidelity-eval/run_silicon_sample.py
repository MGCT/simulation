"""The runner: silicon-sample the GSS extract at one conditioning level.

    uv run python run_silicon_sample.py --backend mock --level 1            # free pipeline check
    uv run python run_silicon_sample.py --backend api --level 2 --k 6 \
        --model Qwen/Qwen2.5-7B-Instruct-Turbo

Design (SPEC Part C):
- Per respondent, their answered items are shuffled (seeded) and split into a
  fixed-size HISTORY POOL (conditioning candidates, first `pool` items) and
  TARGETS (everything else). Targets are identical across levels and k for a
  given respondent+seed, so conditions are directly comparable; the leakage
  guard in conditioning.py enforces pool/target disjointness.
  NOTE: one GSS year caps the depth sweep (median ~20 answered items ->
  pool 10, targets ~10). k in {0, 3, 6, 10} replaces the SPEC's {0,5,15,40}.
- Output: results/synthetic_L{level}_k{k}_{backend}.parquet in the SAME wide
  schema as the real extract, so metrics.distortion_report applies directly.
  Raw replies go to a sibling .jsonl (data costs money — keep everything).
- Mock backend: true answer with p=0.7, uniform option otherwise — a partial-
  fidelity synthetic respondent the metrics should flag as mildly distorted.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data_gss
from conditioning import Respondent, build_prompt

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def parse_answer(reply: str | None, options: list[str], codes: list[float]) -> float | None:
    """Tolerant option matching: exact (case-insensitive) -> unique substring
    -> leading integer for numeric scales. None = parse failure (counted)."""
    if not reply:
        return None
    t = reply.strip().strip('."\'').lower()
    lows = [o.lower() for o in options]
    if t in lows:
        return codes[lows.index(t)]
    hits = [i for i, o in enumerate(lows) if o in t or t in o]
    if len(hits) == 1:
        return codes[hits[0]]
    for tok in t.replace(",", " ").split():
        if tok.isdigit() and tok in [o.strip() for o in options]:
            return codes[options.index(tok) if tok in options else lows.index(tok)]
    return None


def make_respondent(row: pd.Series, answered: list[str], meta: pd.DataFrame,
                    pool: int, rng: np.random.Generator) -> tuple[Respondent, list[str]]:
    order = list(rng.permutation(answered))
    hist_items, targets = order[:pool], order[pool:]
    m = meta.set_index("item_id")
    history = []
    for it in hist_items:
        code = row[it]
        opts, codes = m.loc[it, "options"], m.loc[it, "codes"]
        answer = opts[codes.index(code)] if code in codes else str(code)
        history.append((it, m.loc[it, "question_text"], answer))
    demo = {"age": row["p_age"], "sex": row["p_sex"], "race": row["p_race"],
            "education": row["p_degree"], "political views": row["p_polviews"],
            "party": row["p_partyid"], "region": row["p_region"]}
    return Respondent(rid=row["rid"], demographics=demo, history=history), targets


def mock_reply(row: pd.Series, item: str, options: list[str], codes: list[float],
               rng: np.random.Generator, fidelity: float = 0.7) -> str:
    code = row[item]
    if code in codes and rng.random() < fidelity:
        return options[codes.index(code)]
    return options[rng.integers(0, len(options))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mock", "api"], default="mock")
    ap.add_argument("--level", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--k", type=int, default=0, help="history depth (levels 2/3)")
    ap.add_argument("--pool", type=int, default=10)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-Turbo")
    ap.add_argument("--n", type=int, default=0, help="respondent cap (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--suffix", default="",
                    help="tag suffix, e.g. 'v2w' for the verified codebook wordings")
    args = ap.parse_args()
    if args.level == 1:
        args.k = 0

    df = data_gss.load()
    items = data_gss.items(df)
    meta = data_gss.item_meta(df)
    m = meta.set_index("item_id")
    if args.n:
        df = df.iloc[: args.n]
    rng = np.random.default_rng(args.seed)

    chat = None
    summaries: dict[str, str] = {}
    if args.backend == "api":
        from llm import Chat
        chat = Chat(args.model, temperature=1.0)

    RESULTS.mkdir(exist_ok=True)
    if args.backend == "mock":
        model_short = "mock"
    else:
        import re as _re
        model_short = _re.sub(r"-(instruct|turbo)", "",
                              args.model.split("/")[-1].lower())
        model_short = _re.sub(r"[^a-z0-9.\-]", "", model_short)
    n_label = str(args.n) if args.n else "all"
    tag = f"L{args.level}_k{args.k}_{args.backend}_{model_short}_n{n_label}_s{args.seed}"
    if args.suffix:
        tag += f"_{args.suffix}"
    raw_path = RESULTS / f"synthetic_{tag}.jsonl"
    raw_f = open(raw_path, "w", encoding="utf-8")

    jobs = []  # (rid, item, messages, row)
    out_rows: dict[str, dict] = {}
    for _, row in df.iterrows():
        answered = [c for c in items if pd.notna(row[c])]
        resp, targets = make_respondent(row, answered, meta, args.pool, rng)
        out_rows[resp.rid] = {"rid": resp.rid,
                              **{d: row[d] for d in data_gss.DEMOGRAPHIC_COLUMNS}}
        summary = None
        if args.level == 3 and args.k > 0:
            if args.backend == "api":
                qa = "\n".join(f"Q: {q}\nA: {a}" for (_, q, a) in resp.history[: args.k])
                summary = chat([{"role": "user", "content":
                                 "Summarize this person's views in one short paragraph, "
                                 "third person, based only on these survey answers:\n\n" + qa}],
                               max_tokens=150) or "No summary available."
            else:
                summary = "A person whose views match their listed answers."
            summaries[resp.rid] = summary
        for it in targets:
            msgs = build_prompt(resp, args.level, args.k, it,
                                m.loc[it, "question_text"], m.loc[it, "options"],
                                summary_text=summary)
            jobs.append((resp.rid, it, msgs, row))

    def run_job(job):
        rid, it, msgs, row = job
        opts, codes = m.loc[it, "options"], m.loc[it, "codes"]
        if args.backend == "mock":
            reply = mock_reply(row, it, opts, codes, np.random.default_rng(hash((rid, it)) % 2**32))
        else:
            reply = chat(msgs)
        return rid, it, reply, parse_answer(reply, opts, codes)

    import time
    n_fail, n_done, t0 = 0, 0, time.time()
    print(f"{tag}: {len(jobs)} predictions queued "
          f"(concurrency {args.concurrency if args.backend == 'api' else 1})...",
          flush=True)
    with ThreadPoolExecutor(max_workers=args.concurrency if args.backend == "api" else 1) as ex:
        for rid, it, reply, code in ex.map(run_job, jobs):
            raw_f.write(json.dumps({"rid": rid, "item": it, "reply": reply,
                                    "code": code}, ensure_ascii=False) + "\n")
            n_done += 1
            if code is None:
                n_fail += 1
            else:
                out_rows[rid][it] = code
            if n_done % 250 == 0:
                rate = n_done / (time.time() - t0)
                eta = (len(jobs) - n_done) / max(rate, 1e-9)
                print(f"  {n_done}/{len(jobs)} ({n_fail} parse failures, "
                      f"{rate:.0f}/s, ~{eta / 60:.0f} min left)", flush=True)
    raw_f.close()

    out = pd.DataFrame(list(out_rows.values()))
    out_path = RESULTS / f"synthetic_{tag}.parquet"
    out.to_parquet(out_path)
    print(f"{tag}: {len(jobs)} predictions, {n_fail} parse failures "
          f"({100 * n_fail / max(len(jobs), 1):.1f}%)")
    if chat:
        print("api stats:", chat.stats())
    print(f"wrote {out_path} and {raw_path}")


if __name__ == "__main__":
    main()
