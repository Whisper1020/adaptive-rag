"""Score saved runs without executing retrieval or calling a language model."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from adaptive_rag.infra.vector import fingerprint
from adaptive_rag.retrieval import load_corpus

from . import NEW, OLD, REG, E, read, render, rows, save, sha, unique
from .dataset import check, scan
from .metrics import Case, attribute, documents, map_spans, score


def ids(hits):
    return [h["id"] for h in hits]


def sequence(trace):
    stages = {}
    for key in ("dense", "bm25", "rrf"):
        if any(key in r for r in trace["runs"]):
            stages[key] = list(
                dict.fromkeys(i for r in trace["runs"] for i in ids(r.get(key, [])))
            )
    stages["union"] = list(
        dict.fromkeys(stages.get("dense", []) + stages.get("bm25", []))
    )
    for key in ("merged", "reranked", "final"):
        if trace[key] is not None:
            stages[key] = ids(trace[key])
    return stages


def assess(case, record, corpus, ev, spans):
    out = dict(
        id=case.id,
        type=case.primary_type,
        status=record["status"],
        answerability=case.answerability,
    )
    if record["status"] == "error":
        return dict(
            out, earliest="unknown", error=record["error"], elapsed_ms=record["ms"]
        )
    trace = record["trace"]
    check(
        trace["original"] == case.query
        and trace["queries"] == [case.query]
        and all(r["cache"] == "off" for r in trace["runs"]),
        case.id,
    )
    seq = sequence(trace)

    def measure(keys):
        return score(case, keys, ev, spans)

    out["stages"] = {k: measure(v) for k, v in seq.items()}
    out["docs"] = documents(case, [corpus.chunks[i].source for i in seq["final"]], ev)
    out["ms"] = trace["ms"]
    out["union_ids"] = seq["union"]
    out["contexts"] = {}
    out["first_doc_rank"] = next(
        (
            i
            for i, cid in enumerate(seq["final"], 1)
            if any(
                ev[e]["document"] == corpus.chunks[cid].source
                for claim in case.required
                for group in claim.evidence_sets
                for e in group
            )
        ),
        None,
    )
    for mode, ctx in record["contexts"].items():
        keys = ctx["ids"]
        visible = measure(keys)
        expanded = measure(keys + ctx["skipped"])
        loss = attribute(out["stages"] | dict(context=visible))
        if out["status"] == "degraded":
            loss["unknown"] = trace["failures"]
        visible.update(
            ms=ctx["ms"],
            chars=ctx["chars"],
            pieces=len(keys),
            skipped=len(ctx["skipped"]),
            added=[i for i in keys if i not in seq["final"]],
            extra_evidence=sorted(
                set(visible["evidence"]) - set(out["stages"]["final"]["evidence"])
            ),
            expanded=expanded,
            loss=loss,
            earliest=next(iter(loss), None),
        )
        out["contexts"][mode] = visible
    return out


def dist(numbers):
    a = [v for v in numbers if v is not None]
    if not a:
        return None
    return dict(
        n=len(a),
        mean=round(mean(a), 6),
        p50=round(float(np.percentile(a, 50)), 6),
        p95=round(float(np.percentile(a, 95)), 6),
    )


def avg(v):
    a = [x for x in v if x is not None]
    return round(mean(a), 6) if a else None


def summarize(items):
    group = [x for x in items if x["status"] in ("ok", "empty")]
    result = dict(
        n=len(items),
        status=dict(Counter(x["status"] for x in items)),
        scored=len(group),
        applicable=sum(x["docs"]["all5"] is not None for x in group),
    )
    if not group:
        return result
    result["docs"] = {k: avg(x["docs"][k] for x in group) for k in group[0]["docs"]}
    result["stages"] = {}
    for k in sorted(set.union(*(set(x["stages"]) for x in group))):
        measures = [x["stages"][k] for x in group if k in x["stages"]]
        result["stages"][k] = dict(
            n=len(measures),
            recall=avg(x["recall"] for x in measures),
            all=avg(x["all"] for x in measures),
            negative=sum(bool(x["negative"]) for x in measures),
        )
    result["ms"] = {
        k: dist(x["ms"][k] for x in group)
        for k in group[0]["ms"]
        if k in ("retrieval", "context", "total", "merge")
        or any(x["ms"][k] > 0 for x in group)
    }
    result["contexts"] = {}
    for k in group[0]["contexts"]:
        a = [x["contexts"][k] for x in group]
        result["contexts"][k] = dict(
            recall=avg(x["recall"] for x in a),
            all=avg(x["all"] for x in a),
            negative=sum(bool(x["negative"]) for x in a),
            skipped_questions=sum(bool(x["skipped"]) for x in a),
            skipped_pieces=sum(x["skipped"] for x in a),
            chars=dist(x["chars"] for x in a),
            pieces=dist(x["pieces"] for x in a),
            ms=dist(x["ms"] for x in a),
            loss=dict(Counter(tag for x in a for tag in x["loss"])),
            earliest=dict(Counter(x["earliest"] for x in a if x["earliest"])),
        )
    return result


def regression(path, out):
    # Import the original document-level metric; examples is a namespace at repo root.
    from examples.evaluate_retrieval import metrics

    corpus = load_corpus(OLD)
    qs = unique(rows(REG), "id")
    raw = read(path)
    report = {}
    with (out / "rankings.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for g, group in raw.items():
            check(len(group) == len(qs) == 65, g)
            for r in group:
                t = r["trace"]
                if "reranker" in t:
                    t["reranker"]["model"] = Path(t["reranker"]["model"]).name

                def docs(stage):
                    return [Path(corpus.chunks[k].source).stem for k in ids(t[stage])]

                q = qs[r["id"]]
                required = set(q["relevant_doc_ids"])
                check(
                    q["query"] == t["original"]
                    and metrics(required, docs("final"), docs("merged"))
                    == r["metrics"],
                    r["id"],
                )
                r["metrics"]["recall5"] = len(
                    required.intersection(docs("final"))
                ) / len(required)
                f.write(render(dict(group=g, **r)) + "\n")
            report[g] = dict(
                metrics={
                    k: avg(x["metrics"][k] for x in group) for k in group[0]["metrics"]
                },
                ms={
                    k: dist(x["ms"][k] for x in group)
                    for k in group[0]["ms"]
                    if any(r["ms"][k] for r in group)
                },
            )
    save(
        out / "comparison.json",
        dict(
            corpus=fingerprint(corpus),
            dataset=sha(REG),
            config=sha(E / "manifests/phase5.json"),
            groups=report,
        ),
    )


def analyse(out):
    run = read(out / "run.json")
    check(
        "end" in run and run["lock"] == sha(E / "manifests/lock.json"),
        "incomplete or changed inputs",
    )
    new, _, _, ev, sections = scan(NEW, read(E / "source/links.json"))
    report = {}
    for label, info in run["corpora"].items():
        corpus = new if label == "v2" else load_corpus(OLD)
        check(fingerprint(corpus) == info["fingerprint"], label)
        spans = map_spans(ev, sections, corpus)
        save(out / f"{label}-mapping.json", {k: v for k, v in spans.items() if v})
        for group, meta in info["groups"].items():
            for split, ds in meta["datasets"].items():
                path = E / (
                    "datasets/regression/probes.jsonl"
                    if split == "probes"
                    else f"datasets/{split}/cases.jsonl"
                )
                check(
                    sha(path) == ds["dataset_hash"]
                    and sha(out / ds["file"]) == ds["hash"],
                    split,
                )
                data = unique(rows(out / ds["file"]), "id")
                questions = unique(rows(path), "id")
                check(data.keys() == questions.keys(), split)
                items = [
                    assess(Case.model_validate(q), data[i], corpus, ev, spans)
                    for i, q in questions.items()
                ]
                key = Path(ds["file"]).stem
                (out / (key + ".scores.jsonl")).write_text(
                    "".join(render(x) + "\n" for x in items), "utf8", newline="\n"
                )
                report[key] = dict(
                    overall=summarize(items),
                    types={
                        t: summarize([r for r in items if r["type"] == t])
                        for t in sorted({r["type"] for r in items})
                    },
                )
                a = report[key]["overall"]
                print(key, a["status"], a.get("docs"), a.get("stages", {}).get("final"))
    save(out / "summary.json", report)
    matched = {}
    for label in ["v1", "v2"]:
        matched[label] = unique(rows(out / f"{label}-probes-D.scores.jsonl"), "id")
    save(
        out / "pressure.json",
        [
            dict(
                id=i,
                **{
                    k: {
                        f: group[i].get(f)
                        for f in (
                            "status",
                            "first_doc_rank",
                            "docs",
                            "ms",
                            "stages",
                            "contexts",
                        )
                    }
                    for k, group in matched.items()
                },
            )
            for i in matched["v1"]
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--regression", type=Path)
    p.add_argument("--run", default="rc1")
    args = p.parse_args()
    if args.regression:
        regression(args.regression, E / "results/regression")
    else:
        analyse(E / "results" / args.run)
