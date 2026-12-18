"""Full experiment: Systems A, B, C, the self-improving loop with the gate, ablations,
and one final run on the test split.

    python run_experiment.py                      # offline: BM25 + LSA dense
    python run_experiment.py --dense st           # sentence-transformers embeddings
    python run_experiment.py --dense st --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from srag.data import download, load_examples, load_passages
from srag.gate import GateRule, run_gate
from srag.metrics import by_group, ci, hits_at, mrr, paired_bootstrap
from srag.retrieval import Retriever
from srag.rewrite import DEFAULT, NAMES, LearnedRewriter, features, rewrite


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _build_retriever(args, raw, passages):
    """Build the fixed retriever and choose the dense fusion weight on a TRAIN sample only."""
    log(f"{len(passages)} passages; building retrievers ({args.dense})")
    R = Retriever(passages, dense=args.dense, st_model=args.st_model, reranker=args.reranker)
    tr_fu = [e for e in load_examples(raw, "train") if e.is_followup]
    sample = [tr_fu[i] for i in np.random.default_rng(1).choice(len(tr_fu), 4000, replace=False)]
    q = [rewrite(e, DEFAULT) for e in sample]
    scores = {0.0: hits_at(R.search(q, "bm25"), sample).mean()}
    for w in (0.1, 0.25, 0.5, 1.0):
        R.dense_weight = w
        scores[w] = hits_at(R.search(q, "hybrid"), sample).mean()
    w = max(scores, key=scores.get)
    R.dense_weight = w
    mode = "bm25" if w == 0 else "hybrid"
    log(f"train-tuned dense weight {w} -> main retriever = {mode}; train R@5 by weight: "
        + ", ".join(f"{k}: {100*v:.1f}" for k, v in scores.items()))
    info = {"mode": mode, "dense_weight": w, "dense": args.dense, "reranker": args.reranker,
            "train_tuning_R@5": {str(k): round(100 * float(v), 2) for k, v in scores.items()}}
    return R, info


def _run_split(R, info, raw, split):
    ex = load_examples(raw, split)
    mode, w = info["mode"], info["dense_weight"]
    run = {"examples": ex, "main": {}}
    for s in NAMES:
        log(f"{split}: {mode} / {s} ({len(ex)} queries)")
        run["main"][s] = R.search([rewrite(e, s) for e in ex], mode)
    if split != "train":
        run["dense_current"] = R.search([rewrite(e, "current") for e in ex], "dense")
        run["bm25_last_pair"] = R.search([rewrite(e, DEFAULT) for e in ex], "bm25")
        R.dense_weight = 1.0
        run["hybrid_last_pair"] = R.search([rewrite(e, DEFAULT) for e in ex], "hybrid")
        R.dense_weight = w
        run["dense_last_pair"] = R.search([rewrite(e, DEFAULT) for e in ex], "dense")
    return run


def precompute(args, cache_dir: Path, include_test: bool):
    """Top-10 passages for every split x strategy, plus the System A / ablation runs.

    The test split is retrieved ONLY when include_test is True (i.e. --final_test).
    Train and dev are cached in one file and test in a separate file, so the loop,
    the gate and every dev decision run without ever loading the test split.
    (Older caches that already hold all three splits are still accepted.)
    """
    tag = f"{args.dense}{'_rr' if args.reranker else ''}"
    cache = cache_dir / f"runs_{tag}.pkl"
    test_cache = cache_dir / f"runs_{tag}_test.pkl"
    raw, R = None, None
    if cache.exists():
        runs = pickle.load(open(cache, "rb"))
    else:
        raw = download(args.data)
        passages = load_passages(raw)
        R, info = _build_retriever(args, raw, passages)
        runs = {"retriever": info}
        for split in ["train", "dev"]:
            runs[split] = _run_split(R, info, raw, split)
        pickle.dump(runs, open(cache, "wb"))
    if not include_test:
        runs.pop("test", None)          # never expose test rankings before the final run
        return runs
    if "test" not in runs:
        if test_cache.exists():
            runs["test"] = pickle.load(open(test_cache, "rb"))
        else:
            if R is None:
                raw = download(args.data)
                R, _ = _build_retriever(args, raw, load_passages(raw))
                R.dense_weight = runs["retriever"]["dense_weight"]
            runs["test"] = _run_split(R, runs["retriever"], raw, "test")
            pickle.dump(runs["test"], open(test_cache, "wb"))
    return runs


def strategy_hits(run, k=5):
    ex = run["examples"]
    return {s: hits_at(run["main"][s], ex, k) for s in NAMES}


def feat_matrix(run):
    ex, H = run["examples"], run["main"]
    return np.stack([features(e, H["current"][i][:5], H[DEFAULT][i][:5]) for i, e in enumerate(ex)])


def chosen_ranked(run, choices):
    return [run["main"][c][i] for i, c in enumerate(choices)]


def summarize(name, ranked, examples):
    fu = [i for i, e in enumerate(examples) if e.is_followup]
    exf = [examples[i] for i in fu]
    rf = [ranked[i] for i in fu]
    h5 = hits_at(rf, exf, 5)
    p, lo, hi = ci(h5, exf)
    return {
        "system": name,
        "followup_R@1": round(100 * hits_at(rf, exf, 1).mean(), 2),
        "followup_R@5": round(p, 2), "R@5_CI": [round(lo, 2), round(hi, 2)],
        "followup_R@10": round(100 * hits_at(rf, exf, 10).mean(), 2),
        "followup_MRR@10": round(100 * mrr(rf, exf), 2),
        "first_turn_R@5": round(100 * hits_at([ranked[i] for i, e in enumerate(examples) if not e.is_followup],
                                              [e for e in examples if not e.is_followup], 5).mean(), 2),
        "followup_R@5_by_type": {k: round(v, 2) for k, v in by_group(h5, exf, lambda e: e.da).items()},
        "followup_R@5_by_domain": {k: round(v, 2) for k, v in by_group(h5, exf, lambda e: e.domain).items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dense", default="lsa", choices=["lsa", "st"])
    ap.add_argument("--st_model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="full", choices=["full", "deployable"],
                    help="full = original features incl. gold dialogue act and domain; "
                         "deployable = text/history/retrieval features only")
    ap.add_argument("--min_gain", type=float, default=2.0, help="gate: minimum dev gain (pts)")
    ap.add_argument("--cache", default=None, help="folder with cached rankings (default: --out)")
    ap.add_argument("--final_test", action="store_true", help="run the test split once, at the very end")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache) if args.cache else out
    cache_dir.mkdir(parents=True, exist_ok=True)

    runs = precompute(args, cache_dir, include_test=args.final_test)
    tr, dev = runs["train"], runs["dev"]

    # Only follow-up turns matter for the rewriter; first turns have no history.
    def fu_idx(run):
        return np.array([i for i, e in enumerate(run["examples"]) if e.is_followup])

    tr_fu, dev_fu = fu_idx(tr), fu_idx(dev)
    Xtr, Xdev = feat_matrix(tr)[tr_fu], feat_matrix(dev)[dev_fu]
    Htr = {s: v[tr_fu] for s, v in strategy_hits(tr).items()}
    Hdev = {s: v[dev_fu] for s, v in strategy_hits(dev).items()}
    dev_ex = [dev["examples"][i] for i in dev_fu]

    # Train turns arrive in batches (like new weeks of traffic), split by dialogue.
    rng = np.random.default_rng(args.seed)
    dials = sorted({tr["examples"][i].dial_id for i in tr_fu})
    rng.shuffle(dials)
    batch_of = {d: b % args.rounds for b, d in enumerate(dials)}
    batch = np.array([batch_of[tr["examples"][i].dial_id] for i in tr_fu])

    rule = GateRule(min_gain_pts=args.min_gain)
    current = None                 # None = System B (fixed default rewrite)
    cur_dev_choice = [DEFAULT] * len(dev_fu)
    nogate_model = None
    history, seen = [], np.zeros(len(tr_fu), bool)
    log_rows = []
    for r in range(args.rounds):
        idx = np.where(batch == r)[0]
        # WATCH: run the live version on this batch; a failure is verified when the gold
        # section is not in the top 5. For each failure we also check every rewrite
        # strategy against the gold section ("verified fix").
        live = current.choose(Xtr[idx]) if current else [DEFAULT] * len(idx)
        live_hit = np.array([Htr[c][j] for c, j in zip(live, idx)])
        fails = idx[~live_hit]
        fixable = sum(any(Htr[s][j] for s in NAMES) for j in fails)
        # LEARN: retrain the rewriter on every verified turn seen so far.
        seen[idx] = True
        cand = LearnedRewriter(features=args.features).fit(Xtr[seen], {s: Htr[s][seen] for s in NAMES})
        nogate_model = cand
        cand_choice = cand.choose(Xdev)
        h_cand = np.array([Hdev[c][i] for i, c in enumerate(cand_choice)])
        h_cur = np.array([Hdev[c][i] for i, c in enumerate(cur_dev_choice)])
        # SHIP: the gate, on dev only.
        dec = run_gate(h_cand, h_cur, dev_ex, rule)
        row = {"round": r + 1, "batch_turns": int(len(idx)), "live_failures": int(len(fails)),
               "failure_rate_pct": round(100 * len(fails) / len(idx), 2),
               "verified_fixable_failures": int(fixable),
               "dev_R@5_current": round(100 * h_cur.mean(), 2),
               "dev_R@5_candidate": round(100 * h_cand.mean(), 2),
               "switch_rate_pct": round(100 * np.mean([c != DEFAULT for c in cand_choice]), 2),
               "gate": dec.to_dict()}
        log(f"round {r+1}: failures {len(fails)}/{len(idx)}, dev R@5 {row['dev_R@5_current']} -> "
            f"{row['dev_R@5_candidate']}, ship={dec.ship} ({'; '.join(dec.reasons)})")
        if dec.ship:
            current, cur_dev_choice = cand, cand_choice
        log_rows.append(row)
    json.dump(log_rows, open(out / "loop_log.json", "w"), indent=2)
    pickle.dump({"model": current, "retriever": runs["retriever"]}, open(out / "shipped_rewriter.pkl", "wb"))
    try:  # optional experiment tracking
        import mlflow
        mlflow.set_experiment("self-improving-rag")
        for row in log_rows:
            with mlflow.start_run(run_name=f"round_{row['round']}"):
                mlflow.log_params({"round": row["round"], **{k: str(v) for k, v in vars(rule).items()},
                                   "retriever": runs["retriever"]["mode"]})
                mlflow.log_metrics({"dev_R5_current": row["dev_R@5_current"],
                                    "dev_R5_candidate": row["dev_R@5_candidate"],
                                    "gate_gain": row["gate"]["gain_pts"],
                                    "gate_ci_low": row["gate"]["ci_low"],
                                    "shipped": float(row["gate"]["ship"]),
                                    "failure_rate": row["failure_rate_pct"]})
        log("Logged rounds to MLflow.")
    except ImportError:
        pass

    # ---------- dev summary (used for decisions) ----------
    def system_ranked(run, which):
        ex = run["examples"]
        X = feat_matrix(run)
        if which == "A":
            return run["dense_current"]
        if which == "B":
            return run["main"][DEFAULT]
        if which == "B_no_rewrite":
            return run["main"]["current"]
        if which == "B_keyword_only":
            return run["bm25_last_pair"]
        if which == "B_equal_hybrid":
            return run["hybrid_last_pair"]
        if which == "B_meaning_only":
            return run["dense_last_pair"]
        if which in ("C", "C_no_gate"):
            m = current if which == "C" else nogate_model
            ch = [DEFAULT if not e.is_followup or m is None else None for e in ex]
            fu = [i for i, c in enumerate(ch) if c is None]
            if fu:
                for i, c in zip(fu, m.choose(X[fu])):
                    ch[i] = c
            return chosen_ranked(run, ch)
        if which == "oracle":
            ch = []
            for i, e in enumerate(ex):
                hit = [s for s in NAMES if set(run["main"][s][i][:5]) & e.gold]
                ch.append(DEFAULT if DEFAULT in hit or not hit else hit[0])
            return chosen_ranked(run, ch)
        return run["main"][which]  # a single fixed strategy

    systems = ["A", "B", "C", "B_no_rewrite", "B_keyword_only", "B_meaning_only", "B_equal_hybrid", "C_no_gate", "oracle"]
    dev_table = [summarize(s, system_ranked(dev, s), dev["examples"]) for s in systems]
    dev_table += [summarize(f"fixed:{s}", system_ranked(dev, s), dev["examples"]) for s in NAMES]
    json.dump({"retriever": runs["retriever"], "systems": dev_table, "config": vars(args),
               "gate_rule": vars(rule)}, open(out / "dev_results.json", "w"), indent=2, default=float)

    for row in dev_table:
        log(f"DEV {row['system']:<18} follow-up R@5 {row['followup_R@5']:6.2f}  CI {row['R@5_CI']}  types {row['followup_R@5_by_type']}")
    if not args.final_test:
        log("Test split not touched (pass --final_test once, at the end).")
        return
    # ---------- final test: run ONCE, after every decision is frozen ----------
    log("Final test run (once).")
    test = runs["test"]
    test_table = [summarize(s, system_ranked(test, s), test["examples"]) for s in systems]
    tfu = [i for i, e in enumerate(test["examples"]) if e.is_followup]
    tex = [test["examples"][i] for i in tfu]
    def h5(s):
        rk = system_ranked(test, s)
        return hits_at([rk[i] for i in tfu], tex, 5)
    comparisons = {}
    for a, b, name in [("B", "B_no_rewrite", "H1: rewriting vs no rewriting (B)"),
                       ("C", "B", "H2: C vs B"), ("B", "A", "B vs A"),
                       ("C_no_gate", "C", "no-gate vs gated C")]:
        p, lo, hi = paired_bootstrap(h5(a), h5(b), tex)
        comparisons[name] = {"delta_pts": round(p, 2), "CI95": [round(lo, 2), round(hi, 2)]}
    json.dump({"retriever": runs["retriever"], "systems": test_table, "comparisons": comparisons,
               "config": vars(args), "gate_rule": vars(rule)},
              open(out / "test_results.json", "w"), indent=2, default=float)
    for row in test_table:
        log(f"TEST {row['system']:<14} follow-up R@5 {row['followup_R@5']:6.2f}  CI {row['R@5_CI']}  "
            f"MRR {row['followup_MRR@10']:6.2f}")
    for k, v in comparisons.items():
        log(f"TEST {k}: {v}")


if __name__ == "__main__":
    main()
