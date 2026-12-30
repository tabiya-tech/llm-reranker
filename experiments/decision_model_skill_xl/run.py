"""Steps 3-4: API calls through Vertex, resumable.  run.py practice|test ARM[,ARM...] [--limit N]
Arms: decision:WORDING, lite, flash, attrs (job attributes once per ad, deployed default model). Saves calls.jsonl.
Every request is counted, failed ones too. Stops before the recorded Google spend can pass the cap."""

import argparse
import contextvars
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import common as C
import wordings
from base import VertexLlm, vertex_client

from app.decisions import gemini_client as G
from app.job_context import build_job_description_context
from app.job_ranking.get_job_ranking_service import build_job_ranking_service_factory
from app.job_ranking.prompts.repository import PromptRepository
from app.job_ranking.skill_ranker.decision_step import DecisionReranker
from app.job_ranking.skill_ranker.parser import DecisionAnswerParser
from app.llm.traced import TracedLlmClient
from app.taxonomy.repository import TaxonomyRepository

CAP = 9.5
MODELS = {"lite": "gemini-3.5-flash-lite", "flash": "gemini-3.5-flash", "attrs": "gemini-2.5-flash"}
reqs = contextvars.ContextVar("reqs")
SDK = vertex_client()


def timed(fn, read, **k):
    t = time.perf_counter()
    try:
        r = fn(**k)
    except Exception as e:
        reqs.get().append(
            {
                "ok": False,
                "s": time.perf_counter() - t,
                "error": f"{type(e).__name__}: {str(e)[:200]}",
            }
        )
        raise
    reqs.get().append({"ok": True, "s": time.perf_counter() - t, **read(r)})
    return r


def read_llm(r):
    u = r.usage_metadata
    return {
        "served_by": r.model_version,
        "in": u.prompt_token_count or 0,
        "cached": u.cached_content_token_count or 0,
        "out": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
        "thinking": u.thoughts_token_count or 0,
    }


def read_dec(r):
    return {
        "served_by": "gemini-decision-2 (requested; the response names no model)",
        "in": r.usage.total_input_tokens or 0,
        "out": 0,
    }


class Llm(VertexLlm):  # the repo's client, config, schema and retries; connection on Vertex
    def _client(self):
        m = type(
            "M",
            (),
            {
                "generate_content": staticmethod(
                    lambda **k: timed(SDK.models.generate_content, read_llm, **k)
                )
            },
        )
        return type("C", (), {"models": m})()

    def generate_json(self, prompt, *, purpose="", response_schema=None):
        try:
            return super().generate_json(prompt, purpose=purpose, response_schema=response_schema)
        except Exception as e:
            if "INVALID_ARGUMENT" not in str(e) or response_schema is None:
                raise
            reqs.get()[-1]["schema_rejected"] = (
                True  # as shipped the job fails here; retried without the schema
            )
            return super().generate_json(prompt, purpose=purpose)


class Dec:
    class decisions:
        @staticmethod
        def create(**k):
            for n in range(5):
                try:
                    return timed(SDK.decisions.create, read_dec, **k)
                except Exception as e:
                    code = getattr(e, "code", None) or getattr(e, "status_code", None)
                    if n == 4 or not (
                        code in (408, 429, 500, 502, 503, 504)
                        or "onnect" in type(e).__name__
                        or "Timeout" in type(e).__name__
                    ):
                        raise
                    time.sleep(2**n)

    def close(self):
        pass


G.GeminiDecisionClient._build_sdk = staticmethod(lambda config: Dec())
G.report_usage = lambda u: None


def build(arm):
    if arm.startswith("decision"):
        s = C.settings(RERANKER_SKILL_RANKER="llm")
        tx = TaxonomyRepository().load(s)
        t = PromptRepository().load(s)
        return (
            s,
            DecisionReranker(
                G.GeminiDecisionClient(s.decision),
                wordings.builder(arm.split(":")[1], t),
                DecisionAnswerParser(),
                tx,
            ),
            None,
        )
    s = C.settings(MODELS[arm], RERANKER_SKILL_RANKER="llm")
    svc = build_job_ranking_service_factory(s, TracedLlmClient(Llm(s.llm))).get(s)
    return s, svc._skill_ranker, svc._job_attributes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["practice", "test"])
    p.add_argument("arms")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    ids = (C.PRACTICE if a.split == "practice" else C.TEST)[: a.limit]
    D = C.docs()
    arms = a.arms.split(",")
    B = {}
    for x in arms:
        B[x] = build(x)
    rows = C.saved()
    done = {(r["i"], r["arm"]) for r in rows if "error" not in r}
    total = [C.spent(rows)]
    lock = threading.Lock()
    f = C.CALLS.open("a")
    new = []
    # interleave arms per ad so all see the same network conditions
    todo = [
        (i, x)
        for n, i in enumerate(ids)
        for x in arms[n % len(arms) :] + arms[: n % len(arms)]
        if (i, x) not in done
    ]
    reqs.set([])
    if not todo:
        return print("nothing left to run")
    try:
        SDK.models.generate_content(
            model="gemini-2.5-flash", contents="Reply ok"
        )  # open the connection and token untimed
    except Exception as e:
        print("warm-up:", str(e)[:200])

    def one(t):
        i, arm = t
        s, ranker, attrs = B[arm]
        mine = []
        reqs.set(mine)
        rec = {"i": i, "arm": arm, "split": a.split, "requests": mine}
        if total[0] > CAP:
            return
        try:
            ctx = build_job_description_context(D[i], settings=s)
            if arm == "attrs":
                r = attrs.run(ctx, D[i])
                rec["n_attributes"] = len(r.attribute_estimates)
            else:
                c = C.candidates(D[i], s)
                rec["n"] = len(c)
                r = ranker.run(ctx, c)
                m = r.mapped
                rec.update(
                    essential=m.essential_skills_uuids,
                    optional=m.optional_skills_uuids,
                    off_list=len(m.unmatched_essential) + len(m.unmatched_optional),
                )
                if arm.startswith("decision"):
                    rec["probabilities"] = {
                        x["label"]: {k: round(v, 4) for k, v in x["probabilities"].items()}
                        for x in json.loads(r.raw_response)
                    }
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        with lock:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            total[0] += C.spent([rec])
            new.append(rec)

    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda x: contextvars.copy_context().run(one, x), todo))
    print(
        f"{len(new)}/{len(todo)} runs in {time.time() - t:.0f}s; Google spend so far ${total[0]:.3f}"
    )
    for x in arms:
        N = [r for r in new if r["arm"] == x]
        ok = [r for r in N if "error" not in r]
        q = [z for r in N for z in r["requests"]]
        if N:
            print(
                x,
                f"ok {len(ok)}/{len(N)}",
                "served by",
                {z.get("served_by") for z in q if z["ok"]},
                f"failed requests {sum(not z['ok'] for z in q)}/{len(q)}",
                f"${1000 * C.spent(N) / len(N):.2f}/1000 ads",
                "median s %.1f" % C.np.median([z["s"] for z in q if z["ok"]] or [0]),
                {r.get("error") for r in N if "error" in r} or "",
            )


if __name__ == "__main__":
    main()
