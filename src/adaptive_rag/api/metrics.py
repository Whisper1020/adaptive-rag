import json
import logging
from contextvars import ContextVar

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

ids = ContextVar("ids", default={})
logger = logging.getLogger("adaptive.service")
logger.setLevel(logging.INFO)
if not logger.hasHandlers():
    logger.addHandler(logging.StreamHandler())


def log(event, **fields):
    logger.info(
        json.dumps(dict(event=event, **ids.get(), **fields), ensure_ascii=False)
    )


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()

        def metric(kind, name, *labels):
            return kind("rag_" + name, name, labels, registry=self.registry)

        self.requests = metric(Counter, "requests", "route", "status")
        self.active = metric(Gauge, "active")
        self.elapsed = metric(Histogram, "duration_seconds", "stage")
        self.calls = metric(Counter, "llm_requests", "result")
        self.tokens = metric(Counter, "llm_tokens")
        self.routes = metric(Counter, "routes", "strategy")
        self.rounds = metric(Counter, "retrieval_rounds")
        self.cache = metric(Counter, "cache", "state")
        self.tools = metric(Counter, "tools", "tool", "status")
        self.failures = metric(Counter, "degraded", "reason")
        self.checks = metric(Counter, "checks", "kind", "result")
        self.refused = metric(Counter, "refusals")
        self.transactions = metric(Counter, "transactions", "status")

    def timing(self, stage, seconds):
        self.elapsed.labels(stage).observe(seconds)

    def degrade(self, reason):
        self.failures.labels(reason).inc()
        log("degraded", reason=reason)

    def graph(self, t):
        self.routes.labels(t["strategy"]).inc()
        b = t.get("business", {})
        runs = [row["retrieval"] for row in t["rounds"] if "retrieval" in row]
        business_runs = [
            r["output"]["retrieval"]
            for r in b.get("tool_results", [])
            if "retrieval" in r.get("output", {})
        ]
        rounds = t["retrieval_rounds"] + len(business_runs)
        self.rounds.inc(rounds)
        if source := b.get("plan_source"):
            # Planner.error is a validation code or exception type, never the raw reply.
            log("planner", source=source, reason=b.get("plan_error"))
            if source == "fallback":
                self.degrade("planner_fallback")
        log(
            "route",
            intent=(t["intent"] or {}).get("final", {}).get("label"),
            strategy=t["strategy"],
            rounds=rounds,
            ms=t["ms"],
        )
        for name, ms in (t["ms"] | b.get("ms", {})).items():
            self.timing(name, ms / 1000)
        for failure in t["failures"]:
            label = failure.split(":")[0]
            self.degrade(
                label
                if label
                in (
                    "dense",
                    "bm25",
                    "rerank",
                    "intent",
                    "router",
                    "retrieval",
                    "generate",
                    "agent",
                    "check",
                    "correct",
                )
                else "workflow"
            )
        for r in runs + business_runs:
            for stage, ms in r.get("ms", {}).items():
                self.timing(stage, ms / 1000)
            for run in r.get("runs", []):
                state = run["cache"]
                self.cache.labels(state).inc()
                if state == "error":
                    self.degrade("cache")
                log(
                    "retrieval",
                    backend=run["backend"],
                    cache=state,
                    candidates=len(run.get("rrf", [])),
                    ms=r["ms"],
                )
        for call in t["calls"]:
            if call.get("error") == "OverflowError":
                self.degrade("model_budget")
                continue
            self.calls.labels("ok" if call["success"] else "error").inc()
            self.tokens.inc(call.get("tokens") or 0)
            self.timing("llm", call["ms"] / 1000)
            log(
                "llm",
                stage=call["stage"],
                ok=call["success"],
                ms=call["ms"],
                tokens=call["tokens"],
            )
        for tool in b.get("tool_results", []):
            name, status = tool["tool_name"], tool["status"]
            self.tools.labels(name, status).inc()
            log("tool", name=name, status=status)
        for check in t["checks"]:
            self.checks.labels("faithfulness", check["status"]).inc()
            self.checks.labels("completeness", str(check.get("complete"))).inc()
            log("check", support=check["status"], complete=check.get("complete"))
