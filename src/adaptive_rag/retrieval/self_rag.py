"""Bounded evidence search. Only the serialized, budgeted context is graded."""

from dataclasses import replace
from time import perf_counter

from ..pipeline import RAGPipeline
from ..providers.metrics import Calls
from .context import Context, build_context
from .grading import EvidenceGrader
from .query_rewrite import QueryRewriter


class SelfRAGLoop:
    def __init__(self, pipeline: RAGPipeline, grader: EvidenceGrader | None = None):
        self.pipeline = pipeline
        self.grader = grader or EvidenceGrader()

    async def run(self, original: str, calls: Calls, *, multi: bool = True):
        pipeline = self.pipeline
        s = pipeline.settings
        if multi:
            s = replace(s, context=s.multi_context)
        limit = s.max_retrieval_hops if multi else 1
        rounds = []
        failures = []
        seen = {}
        visible = set()
        context = Context("", ())
        query = original

        partial = None

        def finish(status, reason):
            # Never reuse a previous grade if budget truncation changed the visible set.
            if status == "insufficient" and partial and partial[0] == context.text:
                status = "partial"
            return dict(
                rounds=rounds,
                hits=list(seen.values()),
                context=context,
                retrieval_status=status,
                stop_reason=reason,
                failures=failures,
            )

        for number in range(1, limit + 1):
            row = dict(number=number, query=query, grade_status="not_run")
            rounds.append(row)
            try:
                hits, tr = await pipeline.retrieve(
                    query,
                    allow_rewrite=not multi,
                    rewriter=QueryRewriter(calls.at("single_rewrite")),
                )
            except Exception as exc:
                row["error"] = f"retrieval: {type(exc).__name__}"
                failures.append(row["error"])
                return finish("error", "retrieval_error")
            row["retrieval"] = tr
            failures.extend(tr["failures"])
            row["new_hits"] = [
                h.chunk.chunk_id for h in hits if h.chunk.chunk_id not in seen
            ]
            for h in hits:
                seen.setdefault(h.chunk.chunk_id, h)
            started = perf_counter()
            current = build_context(pipeline.corpus, list(seen.values()), s)
            ids = [c.chunk_id for c in current.evidence]
            added = [key for key in ids if key not in visible]
            row.update(
                context_ms=(perf_counter() - started) * 1000,
                evidence_ids=ids,
                evidence=current.text,
                skipped_ids=list(current.skipped_ids),
                new_evidence=added,
                accumulated=len(seen),
                evidence_count=len(ids),
            )
            context = current
            if not ids:
                return finish("insufficient", "no_evidence")
            if not multi:
                return finish("ungraded", "single_pass")
            if not added:
                return finish("insufficient", "no_new_evidence")
            visible.update(ids)
            started = perf_counter()
            try:
                grade = await self.grader.grade(original, context, calls.at("grade"))
            except Exception as exc:
                failures.append(f"grade: {type(exc).__name__}")
                grade = None
            row["grade_ms"] = (perf_counter() - started) * 1000
            if grade is None:
                row["grade_status"] = "unavailable"
                return finish("unavailable", "grader_unavailable")
            row.update(
                grade=grade.model_dump(),
                grade_status="sufficient" if grade.sufficient else "insufficient",
            )
            partial = (context.text, grade) if grade.independent_ids else None
            if grade.sufficient:
                return finish("sufficient", "sufficient")
            if number == limit:
                return finish("insufficient", "max_hops")
            if not grade.missing_aspect:
                return finish("insufficient", "missing_aspect_empty")
            started = perf_counter()
            rewrite = await QueryRewriter(calls.at("feedback")).rewrite(
                original,
                missing_aspect=grade.missing_aspect,
                previous=tuple(r["query"] for r in rounds),
            )
            row["feedback_ms"] = (perf_counter() - started) * 1000
            if rewrite.reason:
                failures.append(rewrite.reason)
                row["feedback_error"] = rewrite.reason
                return finish(
                    "insufficient",
                    "no_new_query" if "no valid" in rewrite.reason else "rewrite_error",
                )
            query = rewrite.queries[1]
        raise AssertionError("invalid retrieval limit")
