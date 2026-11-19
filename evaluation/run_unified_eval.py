"""
run_unified_eval.py  --  one evaluation protocol for Tables 6, 9, 10 and 11
===========================================================================

Place this file in  AdaptiveRAG/evaluation/  and run it from the repo root:

    python evaluation/run_unified_eval.py --n-hotpot 50 --n-wikihow 50
    python evaluation/run_unified_eval.py --tables          # print tables from cache

What it does
------------
* Loads ONE evaluation set (the same test files used for Table 6).
* Runs EVERY UAMG-RAG configuration that appears in Tables 6, 9, 10 and 11
  through the same rag_pipeline.run_rag() function, on the same questions,
  with the same generator and the same metrics.py scoring.
* Caches every (config, dataset, question) result in results/unified_eval.jsonl
  so the run can be interrupted and resumed.
* Prints Tables 6 (UAMG-RAG rows), 9, 10 and 11, per dataset and pooled,
  with mean, sample SD, n, and a paired-bootstrap 95% CI for every delta
  versus the full model.

Because the full model is evaluated once and reused as the reference row of
Tables 9, 10 and 11, the "Full Model" F1 in the ablation is *by construction*
identical to the UAMG-RAG F1 in Table 6.  That removes the inconsistency the
reviewer raised.

Configuration notes
-------------------
* "full"            : adaptive k, adaptive granularity, uncertainty-gated
                      re-retrieval, max_iter = 2  (Table 5 of the paper).
* "no_uncertainty"  : re-retrieval is NOT gated (tau = -1 -> always refine
                      up to max_iter).  run_rag's skip_uncertainty flag would
                      instead disable re-retrieval entirely, which duplicates
                      the "no_reretrieval" row, so it is not used here.
* "fixed_k"         : k forced to --fixed-k (default 5, matching the
                      Fixed RAG (k=5) baseline of Table 4; the paper's Table 10
                      currently says k=3 -- pick one and use it everywhere).
* Granularity rows  : force_granularity = G1 / G2 / G3 with everything else
                      identical to "full".
"""
import os, sys, json, math, time, random, argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from metrics import (f1_score, rouge_l, evidence_overlap,
                     hallucination_rate, avg)

DATA_DIR = os.path.join(BASE_DIR, "evaluation", "test_sets")
RESULTS  = os.path.join(BASE_DIR, "results")
CACHE    = os.path.join(RESULTS, "unified_eval.jsonl")
os.makedirs(RESULTS, exist_ok=True)


def build_configs(fixed_k: int, max_iter: int, tau: float) -> dict:
    return {
        "full":           dict(max_iter=max_iter, tau=tau),
        "no_intent":      dict(max_iter=max_iter, tau=tau, skip_intent=True),
        "no_effort":      dict(max_iter=max_iter, tau=tau, skip_effort=True),
        "no_reretrieval": dict(max_iter=0),
        "reretrieval_1":  dict(max_iter=1, tau=tau),
        "no_uncertainty": dict(max_iter=max_iter, tau=-1.0),
        "fixed_k":        dict(max_iter=max_iter, tau=tau, force_k=fixed_k),
        "no_granularity": dict(max_iter=max_iter, tau=tau, skip_granularity=True),
        "force_G1":       dict(max_iter=max_iter, tau=tau, force_granularity="G1"),
        "force_G2":       dict(max_iter=max_iter, tau=tau, force_granularity="G2"),
        "force_G3":       dict(max_iter=max_iter, tau=tau, force_granularity="G3"),
    }


# ── evaluation set ─────────────────────────────────────────────────────────
def load_eval_set(n_hp: int, n_wh: int) -> list:
    hp = json.load(open(os.path.join(DATA_DIR, "hotpotqa_test100.json")))[:n_hp]
    wh = json.load(open(os.path.join(DATA_DIR, "wikihow_test100.json")))[:n_wh]
    items = []
    for i, s in enumerate(hp):
        items.append({"dataset": "HotpotQA", "idx": i,
                      "query": s["query"], "answer": s["answer"]})
    for i, s in enumerate(wh):
        items.append({"dataset": "WikiHow", "idx": i,
                      "query": s["query"], "answer": s["answer"]})
    return items


# ── cache ──────────────────────────────────────────────────────────────────
def load_cache() -> dict:
    cache = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            cache[(r["config"], r["dataset"], r["idx"])] = r
    return cache


def append_cache(r: dict):
    with open(CACHE, "a", encoding="utf8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ── failed generations ─────────────────────────────────────────────────────
# rag_pipeline._generate swallows Ollama failures (120 s timeout, server down)
# and returns "[Generation Error]: ..." as if it were the answer, which would
# be scored as F1 = 0.  Such records, and records with an exception or an empty
# answer, are "bad": they are retried on the next run and reported by --check.
GEN_ERR = "[Generation Error]"
OLLAMA_PS = "http://localhost:11434/api/ps"


def is_bad(r: dict) -> bool:
    ans = (r.get("answer") or "").strip()
    return bool(r.get("error")) or not ans or ans.startswith(GEN_ERR)


def patch_generate(timeout: int):
    """Raise the Ollama timeout and turn swallowed failures into exceptions.
    Decoding options stay exactly as rag_pipeline defines them."""
    import rag_pipeline

    class _Requests:                          # forwards to requests, longer timeout
        def __init__(self, real):
            self._real = real
        def __getattr__(self, name):
            return getattr(self._real, name)
        def post(self, *a, **kw):
            kw["timeout"] = timeout
            return self._real.post(*a, **kw)

    rag_pipeline.requests = _Requests(rag_pipeline.requests)
    orig = rag_pipeline._generate

    def _generate(prompt, model):
        out = orig(prompt, model)
        if out.startswith(GEN_ERR):
            raise RuntimeError(out)
        return out

    rag_pipeline._generate = _generate


def gpu_status():
    """Print where Ollama has placed the loaded models (GPU vs CPU), so the
    hardware stated in the paper can be checked against what actually ran."""
    try:
        import requests
        models = requests.get(OLLAMA_PS, timeout=5).json().get("models", [])
    except Exception as e:
        print(f"[Ollama] cannot query {OLLAMA_PS}: {e}")
        return
    if not models:
        print("[Ollama] no model loaded right now (run this while a query is generating)")
    for m in models:
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        pct = 100.0 * vram / size if size else 0.0
        note = "" if pct >= 99 else "   (CPU inference: slow but fine; report this hardware in the paper)"
        print(f"[Ollama] {m.get('name')}: {pct:.0f}% on GPU "
              f"({vram/2**30:.1f} of {size/2**30:.1f} GiB){note}")


def print_check(cache):
    print("\nCHECK  bad = exception, empty answer or '[Generation Error]' (retried on next run)")
    print(f"  {'config':15s} {'dataset':9s} {'n':>4s} {'bad':>4s} {'mean latency':>13s}")
    total_bad = 0
    for cfg in sorted({k[0] for k in cache}):
        for ds in ("HotpotQA", "WikiHow"):
            rs = [cache[k] for k in cache if k[0] == cfg and k[1] == ds]
            if not rs:
                continue
            bad = [r for r in rs if is_bad(r)]
            total_bad += len(bad)
            print(f"  {cfg:15s} {ds:9s} {len(rs):4d} {len(bad):4d} "
                  f"{avg([r['latency_ms'] for r in rs])/1000:11.1f} s")
            for msg in sorted({(r.get("error") or r.get("answer") or "empty answer")[:90]
                               for r in bad})[:3]:
                print(f"      e.g. {msg}")
    print(f"  total bad records: {total_bad}"
          + ("" if total_bad == 0 else "   -> re-run without --tables to retry them"))
    gpu_status()
    return total_bad


# ── run ────────────────────────────────────────────────────────────────────
def run_all(items, configs, cache, timeout=1200):
    patch_generate(timeout)
    from rag_pipeline import run_rag          # imported lazily: loads models
    todo = [(c, it) for c in configs for it in items
            if (c, it["dataset"], it["idx"]) not in cache
            or is_bad(cache[(c, it["dataset"], it["idx"])])]
    print(f"{len(todo)} (config, question) pairs to run, "
          f"{len(cache)} already cached")
    for n, (cname, it) in enumerate(todo, 1):
        if n == 2:
            gpu_status()                      # a model is loaded by now
        kw = configs[cname]
        t0 = time.perf_counter()
        try:
            out = run_rag(it["query"], verbose=False, **kw)
            ans, ctx = out.get("answer", ""), out.get("context", "")
            meta = {k: out.get(k) for k in
                    ("intent", "effort", "granularity", "k", "model")}
            err = None
        except Exception as e:                # keep going, record the error
            ans, ctx, meta, err = "", "", {}, str(e)
        lat = (time.perf_counter() - t0) * 1000.0
        r = {
            "config": cname, "dataset": it["dataset"], "idx": it["idx"],
            "query": it["query"], "gold": it["answer"], "answer": ans,
            "f1": f1_score(ans, it["answer"]),
            "rouge": rouge_l(ans, it["answer"]),
            "overlap": evidence_overlap(ans, ctx),
            "halluc": hallucination_rate(ans, ctx, it["answer"]),
            "latency_ms": lat, "error": err, **meta,
        }
        cache[(cname, it["dataset"], it["idx"])] = r
        append_cache(r)
        print(f"[{n}/{len(todo)}] {cname:15s} {it['dataset']:8s} "
              f"#{it['idx']:3d} F1={r['f1']:.2f} {lat/1000:.1f}s"
              + (f"  ERROR {err}" if err else ""))


# ── statistics ─────────────────────────────────────────────────────────────
def sample_sd(xs):
    if len(xs) < 2:
        return 0.0
    m = avg(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def paired_bootstrap_ci(a, b, iters=5000, seed=0):
    """95% CI of mean(a) - mean(b) with questions resampled in pairs."""
    rnd = random.Random(seed)
    n = len(a)
    if n == 0:
        return (0.0, 0.0)
    diffs = [x - y for x, y in zip(a, b)]
    boots = []
    for _ in range(iters):
        s = [diffs[rnd.randrange(n)] for _ in range(n)]
        boots.append(avg(s))
    boots.sort()
    return (boots[int(0.025 * iters)], boots[int(0.975 * iters)])


def collect(cache, config, dataset=None, metric="f1"):
    """Per-question metric list for a config, ordered by (dataset, idx)."""
    keys = sorted(k for k in cache if k[0] == config
                  and (dataset is None or k[1] == dataset))
    return [cache[k][metric] for k in keys], keys


def row(cache, label, config, ref_config, dataset):
    xs, keys = collect(cache, config, dataset)
    ref, _ = collect(cache, ref_config, dataset)
    if not xs:
        return [label, "n/a", "", "0", "", ""]
    m, sd = avg(xs) * 100, sample_sd(xs) * 100
    aligned = all((ref_config, k[1], k[2]) in cache for k in keys)
    if config == ref_config or len(ref) != len(xs) or not aligned:
        delta = ""
    else:
        d = (avg(xs) - avg(ref)) * 100
        lo, hi = paired_bootstrap_ci(xs, ref)
        delta = f"{d:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]"
    binary = sum(1 for x in xs if x in (0.0, 1.0)) / len(xs) * 100
    return [label, f"{m:.1f}", f"+-{sd:.1f}", str(len(xs)), delta, f"{binary:.0f}%"]


def print_block(title, rows):
    hdr = ["Configuration", "F1 (%)", "SD", "n",
           "Delta vs Full [95% CI]", "share of 0/1 scores"]
    w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    print("\n" + title)
    print("  " + " | ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    print("  " + "-+-".join("-" * x for x in w))
    for r in rows:
        print("  " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))


TABLES = {
    "TABLE 6  (UAMG-RAG rows; baselines come from the baseline_*.py scripts)": [
        ("UAMG-RAG (full model)", "full"),
    ],
    "TABLE 9  Impact of iterative re-retrieval": [
        ("Without re-retrieval (max_iter=0)",   "no_reretrieval"),
        ("With re-retrieval (1 cycle)",         "reretrieval_1"),
        ("With re-retrieval (2 cycles) = full", "full"),
    ],
    "TABLE 10 Component-wise ablation": [
        ("Full model",                    "full"),
        ("w/o intent detection",          "no_intent"),
        ("w/o effort estimation",         "no_effort"),
        ("w/o re-retrieval",              "no_reretrieval"),
        ("w/o uncertainty gating",        "no_uncertainty"),
        ("Fixed k",                       "fixed_k"),
        ("w/o adaptive granularity (G2)", "no_granularity"),
    ],
    "TABLE 11 Fixed vs adaptive granularity": [
        ("G1 (sentence)",   "force_G1"),
        ("G2 (paragraph)",  "force_G2"),
        ("G3 (section)",    "force_G3"),
        ("Adaptive = full", "full"),
    ],
}


def print_tables(cache):
    n_bad = sum(1 for r in cache.values() if is_bad(r))
    if n_bad:
        print(f"\n*** WARNING: {n_bad} failed generations are scored as F1 = 0 in the tables "
              f"below.\n*** These numbers are NOT final. Run --check, then re-run to retry them.")
    for title, spec in TABLES.items():
        for ds in ("HotpotQA", "WikiHow", None):
            rows = [row(cache, lbl, cfg, "full", ds) for lbl, cfg in spec]
            print_block(f"{title}  --  {ds or 'HotpotQA + WikiHow pooled'}", rows)
    # secondary metrics for the full model (Table 6 columns)
    print("\nFull model, secondary metrics (Table 6 columns)")
    for ds in ("HotpotQA", "WikiHow"):
        vals = {m: avg(collect(cache, "full", ds, m)[0]) * 100
                for m in ("rouge", "overlap", "halluc")}
        lat = avg(collect(cache, "full", ds, "latency_ms")[0])
        print(f"  {ds:8s} RougeL={vals['rouge']:.1f}  Overlap={vals['overlap']:.1f}"
              f"  Halluc={vals['halluc']:.1f}  latency={lat:.0f} ms")
    summary = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in cache.items()}
    json.dump(summary, open(os.path.join(RESULTS, "unified_eval_summary.json"),
                            "w"), indent=1)
    print(f"\nPer-query results: {CACHE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-hotpot", type=int, default=50)
    ap.add_argument("--n-wikihow", type=int, default=50)
    ap.add_argument("--fixed-k", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--tables", action="store_true",
                    help="only print tables from the cache, run nothing")
    ap.add_argument("--check", action="store_true",
                    help="only report failed generations and Ollama GPU use, run nothing")
    ap.add_argument("--timeout", type=int, default=1200,
                    help="seconds to wait for one Ollama generation (rag_pipeline uses 120)")
    a = ap.parse_args()
    configs = build_configs(a.fixed_k, a.max_iter, a.tau)
    cache = load_cache()
    if a.check:
        print_check(cache)
        return
    if not a.tables:
        items = load_eval_set(a.n_hotpot, a.n_wikihow)
        run_all(items, configs, cache, a.timeout)
    print_tables(cache)


if __name__ == "__main__":
    main()
