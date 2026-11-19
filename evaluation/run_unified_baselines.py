"""
run_unified_baselines.py  --  Table 6 baselines under the SAME budget as UAMG-RAG
==================================================================================

Place in  AdaptiveRAG/evaluation/  and run from the repo root, after (or before)
run_unified_eval.py:

    python evaluation/run_unified_baselines.py --n-hotpot 50 --n-wikihow 50
    python evaluation/run_unified_baselines.py --tables

Why this script exists
----------------------
The committed baseline scripts give the baselines a much smaller budget than
the proposed model: 30 output tokens at temperature 0, context cut to 400-500
characters, BM25 over only the first 2,000 corpus paragraphs.  UAMG-RAG gets
up to 512 tokens at temperature 0.3, untruncated context and the full corpus.
A reviewer will treat that as an unfair comparison.

Here every baseline uses:
  * the same evaluation questions as run_unified_eval.py,
  * the same generator per query intent (rag_pipeline.MODEL_MAP),
  * the same prompt templates (rag_pipeline.PROMPT_TEMPLATES),
  * the same decoding options (rag_pipeline._generate),
  * untruncated context built from k = 5 paragraph (G2) chunks,
  * BM25 over the full G2 corpus.

Baselines
---------
  bm25        : BM25 (rank_bm25) over G2 paragraphs, top-5 + LLM
  reranker    : bi-encoder top-20 -> cross-encoder ms-marco-MiniLM-L-6-v2 -> top-5 + LLM
                (falls back to bi-encoder order if the cross-encoder cannot load)
  fixed_rag   : dense G2 retrieval, k = 5 + LLM   (the "Fixed RAG (k=5)" row)

Results are cached in results/unified_baselines.jsonl (resumable) with the same
record schema as results/unified_eval.jsonl, and --tables prints the Table 6
rows for the baselines plus the full model if unified_eval.jsonl exists.
"""
import os, sys, json, math, time, argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "evaluation"))

from metrics import (f1_score, rouge_l, evidence_overlap,
                     hallucination_rate, avg)
# failed-generation handling shared with the main script (same folder)
from run_unified_eval import is_bad, patch_generate, gpu_status, print_check

DATA_DIR = os.path.join(BASE_DIR, "evaluation", "test_sets")
RESULTS  = os.path.join(BASE_DIR, "results")
CACHE    = os.path.join(RESULTS, "unified_baselines.jsonl")
EVAL_CACHE = os.path.join(RESULTS, "unified_eval.jsonl")
os.makedirs(RESULTS, exist_ok=True)

K = 5
SOURCE_OF = {"HotpotQA": "hotpotqa", "WikiHow": "wikihow"}


# ── evaluation set (identical to run_unified_eval.py) ─────────────────────
def load_eval_set(n_hp, n_wh):
    hp = json.load(open(os.path.join(DATA_DIR, "hotpotqa_test100.json")))[:n_hp]
    wh = json.load(open(os.path.join(DATA_DIR, "wikihow_test100.json")))[:n_wh]
    items = [{"dataset": "HotpotQA", "idx": i, "query": s["query"], "answer": s["answer"]}
             for i, s in enumerate(hp)]
    items += [{"dataset": "WikiHow", "idx": i, "query": s["query"], "answer": s["answer"]}
              for i, s in enumerate(wh)]
    return items


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf8"):
            if line.strip():
                r = json.loads(line)
                cache[(r["config"], r["dataset"], r["idx"])] = r
    return cache


def append_cache(r):
    with open(CACHE, "a", encoding="utf8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ── retrievers ─────────────────────────────────────────────────────────────
class Retrievers:
    """Lazy-loads the G2 corpus, dense index, BM25 index and cross-encoder."""

    def __init__(self):
        from retriever import _load_index, _model           # repo modules
        self._load_index, self._bienc = _load_index, _model
        self._bm25, self._docs = {}, {}
        self._cross = None
        self._cross_tried = False

    def dense(self, query, source, k):
        index, metas, texts = self._load_index("G2", source)
        qv = self._bienc.encode([query], convert_to_numpy=True,
                                normalize_embeddings=True).astype("float32")
        scores, ids = index.search(qv, k)
        out = []
        for s, i in zip(scores[0], ids[0]):
            if i == -1:
                continue
            m = metas[i]
            out.append({"title": m.get("title", ""), "score": float(s),
                        "text": texts.get(m.get("chunk_id", ""), "")})
        return out

    def bm25(self, query, source, k):
        if source not in self._bm25:
            from rank_bm25 import BM25Okapi
            _, metas, texts = self._load_index("G2", source)
            docs = [{"title": m.get("title", ""),
                     "text": texts.get(m.get("chunk_id", ""), "")} for m in metas]
            docs = [d for d in docs if d["text"].strip()]
            print(f"[BM25] building index over {len(docs)} {source} paragraphs ...")
            self._bm25[source] = BM25Okapi([d["text"].lower().split() for d in docs])
            self._docs[source] = docs
        bm, docs = self._bm25[source], self._docs[source]
        sc = bm.get_scores(query.lower().split())
        top = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k]
        return [{"title": docs[i]["title"], "score": float(sc[i]),
                 "text": docs[i]["text"]} for i in top]

    def rerank(self, query, source, k, first=20):
        cands = self.dense(query, source, first)
        if not self._cross_tried:
            self._cross_tried = True
            try:
                from sentence_transformers import CrossEncoder
                self._cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                print("[Reranker] cross-encoder loaded")
            except Exception as e:
                print(f"[Reranker] cross-encoder unavailable ({e}); "
                      f"falling back to bi-encoder order")
        if self._cross is not None and cands:
            s = self._cross.predict([(query, c["text"]) for c in cands])
            for c, v in zip(cands, s):
                c["score"] = float(v)
            cands.sort(key=lambda c: c["score"], reverse=True)
        return cands[:k]


def build_context(chunks):
    return "\n\n".join(f"[{i+1}] {c['title']}\n{c['text']}"
                       for i, c in enumerate(chunks) if c["text"])


# ── run ────────────────────────────────────────────────────────────────────
def run_all(items, cache, timeout=1200):
    patch_generate(timeout)                   # before _generate is imported below
    from rag_pipeline import _generate, PROMPT_TEMPLATES, MODEL_MAP
    from query_understanding import understand_query
    R = Retrievers()
    methods = {"bm25": R.bm25, "reranker": R.rerank, "fixed_rag": R.dense}
    todo = [(m, it) for m in methods for it in items
            if (m, it["dataset"], it["idx"]) not in cache
            or is_bad(cache[(m, it["dataset"], it["idx"])])]
    print(f"{len(todo)} (baseline, question) pairs to run, {len(cache)} cached")
    for n, (m, it) in enumerate(todo, 1):
        if n == 2:
            gpu_status()                      # a model is loaded by now
        src = SOURCE_OF[it["dataset"]]
        intent = understand_query(it["query"])["intent"]
        t0 = time.perf_counter()
        try:
            chunks = methods[m](it["query"], src, K)
            ctx = build_context(chunks)
            prompt = PROMPT_TEMPLATES[intent].format(context=ctx, query=it["query"])
            ans = _generate(prompt, MODEL_MAP[intent])
            err = None
        except Exception as e:
            ans, ctx, err = "", "", str(e)
        lat = (time.perf_counter() - t0) * 1000.0
        r = {"config": m, "dataset": it["dataset"], "idx": it["idx"],
             "query": it["query"], "gold": it["answer"], "answer": ans,
             "f1": f1_score(ans, it["answer"]), "rouge": rouge_l(ans, it["answer"]),
             "overlap": evidence_overlap(ans, ctx),
             "halluc": hallucination_rate(ans, ctx, it["answer"]),
             "latency_ms": lat, "error": err, "intent": intent,
             "granularity": "G2", "k": K, "model": MODEL_MAP[intent]}
        cache[(m, it["dataset"], it["idx"])] = r
        append_cache(r)
        print(f"[{n}/{len(todo)}] {m:10s} {it['dataset']:8s} #{it['idx']:3d} "
              f"F1={r['f1']:.2f} {lat/1000:.1f}s" + (f"  ERROR {err}" if err else ""))


# ── Table 6 ────────────────────────────────────────────────────────────────
def sample_sd(xs):
    if len(xs) < 2:
        return 0.0
    m = avg(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def paired_t(a, b):
    """Paired t statistic and two-sided p (normal approximation for df >= 30)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return 0.0, 1.0
    m = avg(d)
    sd = sample_sd(d)
    if sd == 0:
        return 0.0, 1.0
    t = m / (sd / math.sqrt(n))
    p = math.erfc(abs(t) / math.sqrt(2))
    return t, p


def print_table6(cache, eval_cache):
    labels = [("BM25 + LLM", "bm25", cache), ("RAG + Reranker", "reranker", cache),
              (f"Fixed RAG (k={K})", "fixed_rag", cache), ("UAMG-RAG (Ours)", "full", eval_cache)]
    n_bad = sum(1 for r in list(cache.values()) + [v for k, v in eval_cache.items() if k[0] == "full"]
                if is_bad(r))
    if n_bad:
        print(f"\n*** WARNING: {n_bad} failed generations are scored as F1 = 0 below.\n"
              f"*** These numbers are NOT final. Run --check, then re-run to retry them.")
    print("\nTABLE 6  Overall performance (all systems: same questions, generator, prompts, decoding)")
    print(f"  {'Model':18s} {'Dataset':9s} {'F1 +- SD':14s} {'RougeL':7s} {'Overlap':8s} {'Halluc':7s} n")
    for ds in ("HotpotQA", "WikiHow"):
        for lbl, cfg, src in labels:
            keys = sorted(k for k in src if k[0] == cfg and k[1] == ds)
            if not keys:
                print(f"  {lbl:18s} {ds:9s} (not run yet)")
                continue
            g = lambda m: [src[k][m] for k in keys]
            print(f"  {lbl:18s} {ds:9s} {avg(g('f1'))*100:5.1f} +- {sample_sd(g('f1'))*100:4.1f}   "
                  f"{avg(g('rouge'))*100:5.1f}   {avg(g('overlap'))*100:5.1f}    "
                  f"{avg(g('halluc'))*100:5.1f}  {len(keys)}")
        # paired t-tests full model vs each dense baseline on this dataset
        kf = sorted(k for k in eval_cache if k[0] == "full" and k[1] == ds)
        for lbl, cfg in ((f"Fixed RAG (k={K})", "fixed_rag"), ("RAG + Reranker", "reranker")):
            kb = [(cfg, ds, k[2]) for k in kf]
            if kf and all(k in cache for k in kb):
                t, p = paired_t([eval_cache[k]["f1"] for k in kf], [cache[k]["f1"] for k in kb])
                print(f"  paired t-test UAMG-RAG vs {lbl} on {ds}: t = {t:.2f}, p = {p:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-hotpot", type=int, default=50)
    ap.add_argument("--n-wikihow", type=int, default=50)
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="only report failed generations and Ollama GPU use, run nothing")
    ap.add_argument("--timeout", type=int, default=1200,
                    help="seconds to wait for one Ollama generation (rag_pipeline uses 120)")
    a = ap.parse_args()
    cache = load_cache(CACHE)
    if a.check:
        print_check(cache)
        return
    if not a.tables:
        run_all(load_eval_set(a.n_hotpot, a.n_wikihow), cache, a.timeout)
    print_table6(cache, load_cache(EVAL_CACHE))
    print(f"\nPer-query results: {CACHE}")


if __name__ == "__main__":
    main()
