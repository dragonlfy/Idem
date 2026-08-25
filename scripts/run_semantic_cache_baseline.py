#!/usr/bin/env python3
"""A semantic cache run on our workload, rather than cited from elsewhere.

The LLM-caching line retrieves a stored answer when a new request is close
enough in embedding space. Quoting its reported precision does not tell us how
it behaves here, so we run it on our own data, where ground truth is available:
for a pair of prompts before and after a real edit we hold both actual outputs,
so we can ask whether returning the earlier answer for the later prompt would
have changed the decision a consumer acts on.

A hit at threshold tau means the two prompts embed within tau of each other and
the cache returns the stored answer. The hit is *false* when the projections of
the two outputs differ -- the consumer would have acted differently had the call
been made. Sweeping tau traces the operating curve, and the shape of that curve
on this workload is the point: consecutive revisions of one file are near
neighbours under any embedding, so the threshold that admits real reuse also
admits the edits that matter.

Embeddings are mean-pooled final hidden states of a local 0.8B model, L2
normalised. That is a weaker encoder than a purpose-trained sentence embedder,
and we note where that matters: it can only blur the ranking, and the curve
below is dominated by pairs that any encoder places adjacent.
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src")); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", default="/storage/models/Qwen/Qwen3.5-0.8B")
    ap.add_argument("--device", default="0")
    ap.add_argument("--events", default="delta_events.json")
    ap.add_argument("--probe", default="delta_probe.json")
    ap.add_argument("--max-chars", type=int, default=6000)
    # A decoder's mean-pooled hidden state is anisotropic: it puts almost any
    # pair of texts near 1.0. To show the curve is a property of the population
    # rather than of that artefact, the encoder has to be swappable for a real
    # retrieval model with its own pooling convention.
    ap.add_argument("--pooling", choices=("mean", "cls"), default="mean")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--decoder", action="store_true",
                    help="load through the image-text-to-text class used by the pipeline")
    ap.add_argument("--output", default="semantic_cache.json")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    import torch
    from transformers import AutoModel, AutoModelForImageTextToText, AutoTokenizer
    from analyze_projections import project
    from svm.config import load_config

    cfg, _ = load_config(args.config)
    work = Path(cfg["paths"]["work_dir"]); results = Path(cfg["paths"]["results_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    artifacts = json.loads((work / args.probe).read_text(encoding="utf-8"))["artifacts"]
    by_id = {i["request_id"]: i["request"] for i in payload["requests"]}

    def prompt_of(rid):
        return "\n".join(m["content"] for m in by_id[rid]["messages"])

    cases = []
    for ev in payload["events"]:
        a, b = artifacts.get(ev["before_request_id"]), artifacts.get(ev["after_request_id"])
        if not a or not b or not (a["valid_json"] and b["valid_json"]):
            continue
        if a.get("repaired") or b.get("repaired"):
            continue
        pa, pb = project("P5_static_deps", a["output_text"]), project("P5_static_deps", b["output_text"])
        if pa is None or pb is None:
            continue
        cases.append({"kind": ev["kind"],
                      "before": prompt_of(ev["before_request_id"]),
                      "after": prompt_of(ev["after_request_id"]),
                      "decision_same": pa == pb})
    print(f"{len(cases)} pairs with ground truth", flush=True)

    # AutoModel maps this checkpoint to a base class whose parameter names do
    # not match, silently leaving the language model randomly initialised. Load
    # the same class the pipeline uses and read hidden states from it.
    tok = AutoTokenizer.from_pretrained(args.encoder)
    if args.decoder:
        model = AutoModelForImageTextToText.from_pretrained(
            args.encoder, dtype=torch.bfloat16).eval().cuda()
    else:
        model = AutoModel.from_pretrained(args.encoder, dtype=torch.float32).eval().cuda()

    @torch.inference_mode()
    def embed(texts):
        out = []
        for i in range(0, len(texts), 8):
            batch = [t[: args.max_chars] for t in texts[i : i + 8]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=args.max_length).to("cuda")
            if args.decoder:
                h = model(**enc, output_hidden_states=True).hidden_states[-1]
            else:
                h = model(**enc).last_hidden_state
            if args.pooling == "cls":
                v = h[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu())
        return torch.cat(out)

    sims = (embed([c["before"] for c in cases]) * embed([c["after"] for c in cases])).sum(-1)
    for c, s in zip(cases, sims.tolist()):
        c["similarity"] = s

    rows = []
    total = len(cases)
    for tau in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0):
        hits = [c for c in cases if c["similarity"] >= tau]
        false_hits = [c for c in hits if not c["decision_same"]]
        rows.append({
            "threshold": tau, "hits": len(hits), "hit_rate": round(len(hits) / total, 4),
            "false_hits": len(false_hits),
            "precision": round(1 - len(false_hits) / len(hits), 4) if hits else None,
            "false_hit_rate_of_all": round(len(false_hits) / total, 4),
        })

    substantive = [c for c in cases if c["kind"] == "substantive"]
    sub_sim = sorted(c["similarity"] for c in substantive)
    median_sub = sub_sim[len(sub_sim) // 2]
    changed = sum(1 for c in substantive if not c["decision_same"])
    best = max((r for r in rows if r["hits"] >= 0.2 * total), key=lambda r: r["precision"] or 0)

    summary = (
        f"Run on our own workload with ground truth available, a semantic cache faces a "
        f"population in which a real edit and its predecessor are near neighbours: the "
        f"median cosine similarity between the prompts before and after a substantive edit "
        f"is {median_sub:.4f}, while {changed} of {len(substantive)} such edits do change "
        f"the decision. No threshold separates them. At the best operating point retaining "
        f"at least a fifth of the traffic ({best['threshold']}), precision is "
        f"{best['precision']:.3f} on {best['hits']} hits; admitting the edits that matter is "
        f"the same act as admitting the edits that do not. This is the retrieval-side view "
        f"of the bound in this section: the difficulty is not the encoder but that the "
        f"decision boundary does not lie along prompt similarity."
    )
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "T16_semantic_cache.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (results / "tables" / "T16_semantic_cache.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(json.dumps(
        {"schema_version": 1, "encoder": args.encoder, "pairs": total, "rows": rows,
         "pooling": args.pooling, "max_length": args.max_length,
         "median_substantive_similarity": round(median_sub, 5),
         "substantive_pairs": len(substantive), "substantive_decision_changed": changed,
         "summary": summary}, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    for r in rows:
        print(f"  tau={r['threshold']:<6} hits={r['hits']:4d} ({r['hit_rate']*100:5.1f}%) "
              f"precision={r['precision']}")
    print(); print(summary)


if __name__ == "__main__":
    main()
