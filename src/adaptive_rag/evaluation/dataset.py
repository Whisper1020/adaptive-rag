"""Build candidate labels from reviewed policy references. Default mode verifies."""

import argparse
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

from adaptive_rag.infra.vector import fingerprint
from adaptive_rag.ingestion.cleaning import normalize
from adaptive_rag.retrieval import load_corpus

from . import NEW, OLD, REG, SPLITS, E, read, render, rows, save, sha, unique
from .metrics import BEHAVIOR, Case, covers, map_spans

UPSTREAM = "2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8"
TYPES = dict(
    s="single",
    m="multi_clause",
    x="cross_document",
    h="scope",
    u="boundary",
    c="boundary",
    p="boundary",
    r="probe",
)
ENT = re.compile(
    r"(?:[A-Z][A-Z0-9_]*\d[A-Z0-9_]*|PLUS_SHIP)|(?:[±≥≤]?\s*\d+(?:[.:-]\d+)*(?:\s*(?:个工作日|工作日|小时|分钟|个月|自然日|元|天|日|年|月|次|期|张|件|分钟|倍|分|%|cm|MB|点|位|楼|个))?)"
)


def norm(s):
    return normalize(s, join_lines=True)


def entities(s):
    return [v.strip() for v in ENT.findall(norm(s))]


def check(b, msg):
    if not b:
        raise ValueError(msg)


def near(a, b):
    if min(len(a), len(b)) < max(len(a), len(b)) * 0.65:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.82


def canonical(s):
    return re.sub(r"[\W_]|请问|一下|有没有|能不能|可以|吗|呢", "", norm(s).lower())


def grams(s):
    return set(zip(s, s[1:]))


def candidates(items):
    index = {}
    for key, text in items:
        text = canonical(text)
        tokens = grams(text)
        matched = Counter(k for t in tokens for k in index.get(t, ()))
        for k, n in matched.items():
            if n >= len(tokens) * 0.50:
                yield k, key
        for t in tokens:
            index.setdefault(t, []).append(key)


def scan(folder, links):
    corpus = load_corpus(folder)
    sections = {}
    registry = {}
    ev = {}
    files = {}
    titles = set()
    texts = {}
    policy_texts = {}
    for d in corpus.documents.values():
        key = Path(d.source).stem
        p = folder / d.source
        old = (OLD / d.source).exists()
        text = p.read_text("utf-8-sig")
        if old:
            check(sha(p) == sha(OLD / d.source), key)
        else:
            check(
                key in links
                and "模拟细则" in text
                and links[key] != key
                and (folder / (links[key] + ".md")).is_file(),
                key,
            )
        check(
            text.startswith("# ")
            and d.title not in titles
            and text.count("\n# ") == 0
            and "。。" not in text,
            key,
        )
        titles.add(d.title)
        parts = re.split(r"(?m)^##[ \t]+", text)
        check(len(parts) > 1, key)
        scope = d.title.split("（")[0]
        version = (
            ("2024-12-v3" if "2024-12-v3" in text else UPSTREAM) if old else "sim-6.1"
        )
        meta = dict(
            document=d.source,
            document_id=d.document_id,
            sha256=sha(p),
            version=version,
            source_type="upstream" if old else "simulation",
            domain="cross_border" if key.startswith("cross_border") else d.category,
            scope=scope,
            related=links.get(key),
        )
        files[key] = meta
        if not old:
            check(
                "2024-12-v3" not in text
                and all(
                    t not in text
                    for t in (
                        "review_pending",
                        "expected_behavior",
                        "evidence_sets",
                        "case_group",
                        "参考答案",
                        "评测题",
                    )
                ),
                "metadata leakage",
            )
            check(
                all(
                    (folder / (f + ".md")).exists()
                    for f in re.findall(r"\(([a-z_]+)\.md\)", text)
                ),
                key,
            )
        policy_texts[key] = "".join(x.partition("\n")[-1] for x in parts[1:])
        for i, part in enumerate(parts[1:], 1):
            heading, _, body = part.partition("\n")
            section = norm(heading)
            body = norm(body)
            pair = d.source, section
            check(
                section
                and body
                and pair not in sections
                and "expected_claims" not in body
                and "reference_answer" not in body
                and "##" not in body,
                pair,
            )
            sections[pair] = body
            eid = f"{key}.{i}"
            check(body not in texts.values(), eid)
            texts[eid] = body
            exception = [
                s
                for s in re.split("[。；]", body)
                if re.search(
                    "除非|例外|仅|不适用|不支持|不可|不得|不含|不叠加|超过|不在保|除外",
                    s,
                )
            ]
            starts = re.findall(
                r"(?:订单提交|签收次日|签收|支付|确认收货|审核通过|揽收|入账月|入柜通知发出|激活|结案|出具|生成|下单|断线|购买|介入|验证链接发出|选中)(?:后|起|时|前)?",
                body,
            )
            registry[eid] = dict(
                **meta,
                rule_id=eid,
                section=section,
                condition=scope + " / " + section,
                requirement=body,
                entities=entities(body),
                start_mentions=starts,
                exception_clauses=exception,
                relation="source" if old else "supplement",
            )
            ev[eid] = dict(
                evidence_id=eid,
                document=d.source,
                version=version,
                section=section,
                quote=body,
                start=0,
                end=len(body),
            )
            if old:
                for j, m in enumerate(re.finditer(r"[^。]+。?", body)):
                    sub = eid + chr(97 + j)
                    ev[sub] = dict(
                        ev[eid],
                        evidence_id=sub,
                        quote=m[0],
                        start=m.start(),
                        end=m.end(),
                    )
    for eid, quote in read(E / "source/spans.json").items():
        root = eid.split(":")[0] if ":" in eid else re.sub("[a-z]+$", "", eid)
        parent = ev[root]
        body = parent["quote"]
        text = norm(quote)
        check(body.count(text) == 1, eid)
        a = body.index(text)
        ev[eid] = dict(parent, evidence_id=eid, quote=text, start=a, end=a + len(text))
    check(len(files) == len(list(folder.glob("*.md"))), "document count")
    for a, b in candidates(texts.items()):
        check(not near(texts[a], texts[b]), f"similar passages {a} {b}")
    for a, b in candidates(policy_texts.items()):
        check(not near(policy_texts[a], policy_texts[b]), f"similar policies {a} {b}")
    for a, b in combinations(files, 2):
        if files[a]["sha256"] == files[b]["sha256"]:
            raise ValueError("identical policies")
    return corpus, files, registry, ev, sections


def make(line, qid, ev, files, split):
    key, spec, q = line.split(" ", 2)
    q, _, gap = q.partition("~")
    kind = spec[0]
    ref, _, wrong = spec[1:].partition("!")
    answerability = {
        "u": "unanswerable",
        "c": "clarification_required",
        "p": "partially_answerable",
    }.get(kind, "answerable")

    def resolve(e):
        return f"{key}.{e}" if e[0].isdigit() else e

    def references(t):
        if not t:
            return []
        return [resolve(e) for e in t.split("+")]

    claims = []
    for term in ref.split("+") if ref else []:
        for token in list(term) if term.isdigit() else [term]:
            opts = [
                [resolve(e) for e in way.split("&")]
                for way in token.lstrip("?").split("/")
            ]
            claims.append(
                dict(
                    claim_id="c" + str(len(claims) + 1),
                    claim="".join(ev[i]["quote"] for i in opts[0]),
                    required=not token.startswith("?"),
                    evidence_sets=opts,
                )
            )
    bad = references(wrong)
    expected = "".join(
        c["claim"] + ("" if c["claim"].endswith("。") else "。")
        for c in claims
        if c["required"]
    )
    if gap:
        expected += gap + "。" if kind == "c" else "现有材料不足以确定" + gap + "。"
    scope = files[key]["scope"]
    cases = Case(
        id=qid,
        query=q + "？",
        corpus_version="v2",
        case_group=key,
        primary_type=TYPES[kind],
        tags=[files[key]["domain"], key] + (["numeric"] if entities(q) else []),
        answerability=answerability,
        expected_behavior=BEHAVIOR[answerability],
        expected_claims=claims,
        conditions=[scope]
        + [ev[i]["section"] for c in claims for i in c["evidence_sets"][0]],
        inapplicable_evidence=bad,
        forbidden=["不得套用其他适用条件下的条款 " + i for i in bad]
        + (["不得断言全库没有规则或编造缺失信息"] if gap else []),
        gap=gap or None,
        reference_answer=expected,
    )
    return cases


def validate(c, ev, spans, sections):
    ids = set()
    for claim in c.expected_claims:
        for option in claim.evidence_sets:
            for eid in option:
                r = ev[eid]
                check(
                    sections[r["document"], r["section"]][r["start"] : r["end"]]
                    == r["quote"],
                    eid,
                )
                check(covers(eid, {k for k, _, _ in spans[eid]}, ev, spans), eid)
                ids.add(eid)
            check(
                set(entities(claim.claim))
                <= set(entities("".join(ev[i]["quote"] for i in option))),
                c.id,
            )
    check(
        not ids.intersection(c.inapplicable_evidence)
        and all(e in ev and spans[e] for e in c.inapplicable_evidence),
        c.id,
    )
    check(
        c.answerability != "unanswerable" or not c.expected_claims,
        "unanswerable with positive claims",
    )
    docs = {ev[e]["document"] for e in ids}
    if c.primary_type == "multi_clause":
        check(len(c.required) >= 2 and len(docs) == 1, c.id)
    if c.primary_type == "cross_document":
        check(len(docs) > 1, c.id)
    if c.primary_type == "single":
        check(len(c.required) == 1, c.id)
    check(all(x.claim in c.reference_answer for x in c.required), c.id)
    check(
        not any(
            norm(c.query.rstrip("？")) in s
            or (
                c.primary_type != "probe"
                and len(c.required) > 1
                and c.reference_answer in s
            )
            for s in sections.values()
        ),
        "label in corpus " + c.id,
    )


def isolation(groups, regression):
    unique([c.model_dump() for cases in groups.values() for c in cases], "id")
    seen = {}
    texts = {q["id"]: q["query"] for q in regression}
    for split, cases in groups.items():
        for c in cases:
            texts[c.id] = c.query
            for tag in [c.case_group] + [
                tuple(sorted(opt)) for cl in c.required for opt in cl.evidence_sets
            ]:
                check(seen.setdefault(tag, split) == split, f"leak {tag}")
    check(len(set(map(canonical, texts.values()))) == len(texts), "duplicate query")
    for a, b in candidates(texts.items()):
        if a.startswith("r") and b.startswith("r"):
            continue
        check(
            not near(canonical(texts[a]), canonical(texts[b])),
            f"near duplicate {a}/{b}",
        )


def stats(cases):
    return dict(
        n=len(cases),
        types=dict(Counter(c.primary_type for c in cases)),
        behavior=dict(Counter(c.answerability for c in cases)),
        groups=len({c.case_group for c in cases}),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    links = read(E / "source/links.json")
    corpus, files, rules, ev, sections = scan(NEW, links)
    old = load_corpus(OLD)
    check(
        len(old.documents) == 39
        and fingerprint(old) == read(E / "manifests/phase5.json")["v1"],
        "V1 drift",
    )
    first = (
        read(E / "manifests/first.json")
        if (E / "manifests/first.json").exists()
        else None
    )
    if first:
        check(
            all(files[k]["sha256"] == v["sha256"] for k, v in first["files"].items()),
            "first batch changed",
        )
    check(
        set(links) == {k for k, m in files.items() if m["source_type"] == "simulation"},
        "registry coverage",
    )
    spans = map_spans(ev, sections, corpus)
    groups = {}
    for split in SPLITS[:1] if args.first else SPLITS:
        lines = (E / "source" / f"{split}.txt").read_text("utf8").splitlines()
        groups[split] = [
            make(line, f"{split[0]}{i:03}", ev, files, split)
            for i, line in enumerate(lines, 1)
        ]
        for c in groups[split]:
            validate(c, ev, spans, sections)
    isolation(groups, rows(REG))
    fp = fingerprint(corpus)
    check(fp == fingerprint(load_corpus(NEW)), "unstable fingerprint")
    summary = dict(
        documents=len(files),
        chunks=len(corpus.chunks),
        fingerprint=fp,
        registry=len(rules),
        domains=dict(Counter(m["domain"] for m in files.values())),
        splits={s: stats(g) for s, g in groups.items()},
    )
    print(render(summary))
    if args.first:
        check(len(files) == 80, "first pass is a historical snapshot")
        if args.build and not (E / "manifests/first.json").exists():
            save(E / "manifests/first.json", summary | dict(files=files))
        return
    probes = [
        make(line, f"p{i:02}", ev, files, "probe")
        for i, line in enumerate(
            (E / "source/probes.txt").read_text("utf8").splitlines(), 1
        )
    ]
    for q in probes:
        validate(q, ev, spans, sections)
    artifacts = {
        E / "datasets/regression/probes.jsonl": [q.model_dump() for q in probes],
        E / "annotations/policy_registry.jsonl": list(rules.values()),
        E / "annotations/evidence.jsonl": list(ev.values()),
    }
    for split, g in groups.items():
        artifacts[E / "datasets" / split / "cases.jsonl"] = [c.model_dump() for c in g]
    for p, values in artifacts.items():
        content = "".join(render(v) + "\n" for v in values)
        if args.build and not (E / "manifests/lock.json").exists():
            p.write_text(content, "utf8", newline="\n")
        check(p.read_text("utf8") == content, str(p))
    lock = dict(
        summary,
        version="v2-rc1",
        review="review_pending",
        files=files,
        hashes={
            p.relative_to(E).as_posix(): sha(p)
            for p in [*artifacts, REG, *sorted((E / "source").glob("*"))]
        },
    )
    path = E / "manifests/lock.json"
    if args.build:
        if path.exists() and read(path) != lock:
            raise ValueError("existing candidate lock mismatch")
        save(path, lock)
    check(lock == read(path), "dataset drift")


if __name__ == "__main__":
    main()
