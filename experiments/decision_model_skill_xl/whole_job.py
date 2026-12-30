"""API calls, resumable; every answer goes to whole_job_calls.jsonl.
whole_job.py practice            10 practice ads: today's LLM twice, and each wording for Decision 2 and Jev (attributes only)
whole_job.py test ARM[,ARM]      56 test ads. ARM: decision, jev = whole jobs through the reranker's own rank(), every step a decision
                               model, frozen settings; llm = the same with today's LLM, on 20 of the ads; llmA, llmB = attributes only"""

import contextvars
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import common as C
import httpx
import run
import wordings
from base import HERE
from decision_attributes import DecisionJobAttributes

from app.decisions.base import DecisionClient, DecisionConfig
from app.decisions.types import ChoiceAnswer
from app.job_context import build_job_description_context
from app.job_ranking.get_job_ranking_service import build_job_ranking_service_factory
from app.job_ranking.prompts.repository import PromptRepository
from app.job_ranking.skill_ranker.decision_step import DecisionReranker
from app.job_ranking.skill_ranker.parser import DecisionAnswerParser
from app.llm.traced import TracedLlmClient

OUT = HERE / "whole_job_calls.jsonl"
CAP, JEV_CAP = float(os.environ.get("CAP", 1.85)), 0.50
MARGIN = 0.02  # USD; MARGIN per call in flight
JEV = "jev-1.16.0"
JEV_PER_M = 0.021  # until 2026-12-31 UTC, then .042
SORT_WORDING = json.loads((HERE / "frozen.json").read_text())["decision_wording"]
TIMED20 = sorted(
    C.TEST[k] for k in C.np.random.default_rng(C.SEED).choice(len(C.TEST), 20, replace=False)
)
purpose = contextvars.ContextVar("purpose", default="")
_timed = run.timed


def timed(fn, read, **k):
    try:
        return _timed(fn, read, **k)
    finally:
        run.reqs.get()[-1]["purpose"] = purpose.get()


run.timed = (
    timed  # tags each request with its step (approximate only if two steps end at the same instant)
)


class Llm(run.Llm):
    def generate_json(self, prompt, *, purpose="", response_schema=None):
        globals()["purpose"].set(purpose)
        return super().generate_json(prompt, purpose=purpose, response_schema=response_schema)


class Decision2(run.G.GeminiDecisionClient):
    def _decide(self, c, q, *, purpose):
        globals()["purpose"].set(purpose)
        return super()._decide(c, q, purpose=purpose)


class Jev(DecisionClient):
    """Same questions to TypeSafe's POST /v1/systemone. Needs TYPESAFE_API_KEY."""

    def __init__(self):
        super().__init__(DecisionConfig(provider="typesafe", model=JEV))
        key = os.environ["TYPESAFE_API_KEY"]
        self.http = httpx.Client(
            base_url="https://api.typesafe.ai",
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
        )
        self.pool = ThreadPoolExecutor(16)

    def _post(self, **body):
        for n in range(5):
            try:

                def call(**b):
                    r = self.http.post("/v1/systemone", json=b)
                    if r.status_code != 200:
                        raise httpx.HTTPStatusError(
                            f"{r.status_code} {r.text[:150]}", request=r.request, response=r
                        )
                    return r.json()

                return timed(
                    call,
                    lambda r: {"served_by": r["model"], "in": r["usage"]["input_tokens"], "out": 0},
                    **body,
                )
            except httpx.HTTPError as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if n == 4 or (code and code not in (408, 429, 500, 502, 503, 504, 529)):
                    raise
                time.sleep(2**n)

    def _decide(self, context, questions, *, purpose):
        globals()["purpose"].set(purpose)
        parts = [questions[k : k + 200] for k in range(0, len(questions), 200)]

        def ask(p):
            a = self._post(
                state=context,
                model=JEV,
                questions={
                    f"s{k}": {
                        "type": "choice",
                        "instructions": q.instructions,
                        "criteria": q.options,
                    }
                    for k, q in enumerate(p)
                },
            )["answers"]
            return [
                ChoiceAnswer(
                    choice=a[f"s{k}"]["choice"],
                    probabilities=a[f"s{k}"].get("probabilities") or a[f"s{k}"]["confidence"],
                )
                for k in range(len(p))
            ]

        if len(parts) == 1:
            return ask(parts[0])
        f = [self.pool.submit(contextvars.copy_context().run, ask, p) for p in parts]
        return [x for g in f for x in g.result()]


def service(kind):
    s = C.settings("gemini-2.5-flash", RERANKER_SKILL_RANKER="llm")
    return build_job_ranking_service_factory(s, TracedLlmClient(Llm(s.llm))).get(s)


def swap(svc, client, **w):
    """every model step of the job pipeline -> decision model"""
    t = PromptRepository().load(svc.settings)
    tx = svc._job_attributes._taxonomy
    svc._skill_ranker = DecisionReranker(
        client, wordings.builder(SORT_WORDING, t), DecisionAnswerParser(), tx
    )
    svc._job_attributes = DecisionJobAttributes(client, svc._job_attributes, **w)
    return svc


def saved():
    return [json.loads(x) for x in OUT.open()] if OUT.exists() else []


def usd(r, jev=False):
    return sum(
        q.get("in", 0) * JEV_PER_M / 1e6 if q.get("served_by", "").startswith("jev") else C.cost(q)
        for q in r["requests"]
        if q["ok"] and q["served_by"].startswith("jev") == jev
    )


def go(split, todo, make, workers):
    rows = saved()
    done = {(r["i"], r["arm"]) for r in rows if "error" not in r}
    todo = [t for t in todo if t not in done]
    total = [sum(usd(r, j) for r in rows) for j in (0, 1)]
    fly = [0]
    lock = threading.Lock()
    f = OUT.open("a")
    D = C.docs()
    new = []

    def one(t):
        i, arm = t
        mine = []
        run.reqs.set(mine)
        rec = {"i": i, "arm": arm, "split": split, "requests": mine}
        with lock:
            if total[0] + MARGIN * (fly[0] + 1) > CAP or total[1] > JEV_CAP:
                print("SPEND LIMIT: skipped", t)
                return
            fly[0] += 1
        t0 = time.perf_counter()
        try:
            rec.update(make[arm](D[i]))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["wall_s"] = time.perf_counter() - t0
        with lock:
            fly[0] -= 1
            total[0] += usd(rec)
            total[1] += usd(rec, True)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            new.append(rec)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda t: contextvars.copy_context().run(one, t), todo))
    print(
        f"{split}: {len(new)}/{len(todo)} runs in {time.time() - t0:.0f}s; recorded so far: Google ${total[0]:.3f}, TypeSafe ${total[1]:.4f}"
    )
    for a in dict.fromkeys(a for _, a in todo):
        N = [r for r in new if r["arm"] == a]
        q = [z for r in N for z in r["requests"]]
        print(
            f"  {a}: ok {sum('error' not in r for r in N)}/{len(N)}; served by {sorted({z['served_by'] for z in q if z['ok']})}; failed requests {sum(not z['ok'] for z in q)}/{len(q)}; median {C.np.median([r['wall_s'] for r in N] or [0]):.2f}s; errors {({r['error'] for r in N if 'error' in r}) or 'none'}"
        )


def attrs(step, s):
    def f(doc):
        r = step.run(build_job_description_context(doc, settings=s), doc)
        return {
            "attributes": r.attributes,
            "activities": list(r.work_activity_ids),
            "raw": r.raw_response,
        }

    return f


def whole(svc):
    step = svc._job_attributes
    box = {}

    class Spy:  # keeps the raw answer; rank() doesn't return it
        def __getattr__(self, k):
            return getattr(step, k)

        def run(self, ctx, doc, **k):
            r = step.run(ctx, doc, **k)
            box[doc["job_id"]] = r.raw_response
            return r

    svc._job_attributes = Spy()

    def f(doc):
        r = svc.rank(doc)
        d = r.ranked_document
        j = d.model_dump(mode="json")
        sk = d.llm_classified_skills
        return {
            "timings": r.timings,
            "attributes": d.llm_job_attributes.attributes,
            "activities": [w["id"] for w in j["work_activity"]["items"]],
            "summary_len": len(d.llm_job_attributes.summary),
            "essential": [x.uri for x in sk.essential],
            "optional": [x.uri for x in sk.optional],
            "raw": box.pop(doc["job_id"]),
        }

    return f


def warm(*clients):
    from app.decisions.types import ChoiceQuestion

    run.reqs.set([])
    for c in clients:
        c.decide(
            "Title: Cook",
            [
                ChoiceQuestion(
                    instructions="Is it a kitchen job?", options={"yes": "yes", "no": "no"}
                )
            ],
            purpose="warm",
        )
    run.SDK.models.generate_content(model="gemini-2.5-flash", contents="Reply ok")


def main():
    cmd = sys.argv[1]
    svc = service("llm")
    s = svc.settings
    llm = svc._job_attributes
    d2, jev = Decision2(s.decision), Jev()
    warm(d2, jev)
    if cmd == "practice":
        make = {"llmA": attrs(llm, s), "llmB": attrs(llm, s)}
        for n, c in (("decision", d2), ("jev", jev)):
            for w in (("plain", "top"), ("guided", "main"), ("spelled", "top")):
                make[f"{n}:{w[0]}+{w[1]}"] = attrs(DecisionJobAttributes(c, llm, *w), s)
        go("practice", [(i, a) for i in C.PRACTICE for a in make], make, 8)
    else:
        z = json.loads((HERE / "frozen_attributes.json").read_text())
        arms = sys.argv[2].split(",")
        make = {"llmA": attrs(llm, s), "llmB": attrs(llm, s)}
        if "llm" in arms:
            make["llm"] = whole(service("llm"))
        for n, c in (("decision", d2), ("jev", jev)):
            if n in arms:
                make[n] = whole(swap(service("llm"), c, **z[n]))
        ids = {"llm": TIMED20, "llmA": [i for i in C.TEST if i not in TIMED20]}
        todo = [(i, a) for i in C.TEST for a in arms if i in ids.get(a, C.TEST)]
        go("test", todo, make, 4)


if __name__ == "__main__":
    main()
