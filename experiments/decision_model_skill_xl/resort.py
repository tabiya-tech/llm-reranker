"""Paid. Re-sorts the 56 test ads on the all-mpnet-base-v2 lists, frozen wordings and settings. resort.py check | resort.py ARMS CAP_USD WORKERS
decision, jev: whole jobs through rank(), every step a decision model (gives sorting answers and whole-job times). flash25, flash, lite: sorting only.
Each process writes its own resort_ARMS_calls.jsonl and stops before its own Google cap."""

import json
import os
import sys

import common as C
import lists as M
import whole_job as A
from base import HERE as H

LISTS = json.loads((H / "lists.json").read_text())["mpnet"]
FLOOR = json.loads((H / "frozen_floors.json").read_text())["mpnet"]
os.environ["CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY"] = str(FLOOR)
A.MARGIN = 0.08
ORIG = C.docs()


def doc(i):
    """mpnet skill links; title links stay as they were (the reranker's one floor covers both, so titles under the old 0.60 are dropped here)"""
    d = M.relinked(i, "mpnet")
    for e in d["classification"]["entities"]:
        if e["entity_type"] == "occupation":
            e["linked_entities"] = [
                x for x in e["linked_entities"] if x["similarity_score"] >= 0.60
            ]
    return d


DOCS = {i: doc(i) for i in C.TEST}
C.docs = lambda: DOCS
MODEL = {
    "flash25": "gemini-2.5-flash",
    "flash": "gemini-3.5-flash",
    "lite": "gemini-3.5-flash-lite",
}


def check():
    svc = A.service("llm")
    s = svc.settings
    assert s.classified_linked_entity_min_similarity == FLOOR
    bad = [
        i
        for i in C.TEST
        if {c.esco_uuid for c in C.candidates(DOCS[i], s)} != {x["uuid"] for x in LISTS[i]}
    ]
    print("lists differing from the frozen ones:", len(bad))
    step = A.DecisionJobAttributes(None, svc._job_attributes)

    def f(d, s):
        return step.context(A.build_job_description_context(d, settings=s), d)

    new = {i: f(DOCS[i], s) for i in C.TEST}
    C.settings(CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY="0.60")
    svc0 = A.service("llm")
    step = A.DecisionJobAttributes(None, svc0._job_attributes)
    print(
        "ads whose attributes input changed:",
        sum(f(ORIG[i], svc0.settings) != new[i] for i in C.TEST),
        "of",
        len(C.TEST),
    )
    os.environ["CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY"] = str(FLOOR)


def sorter(arm):
    s = C.settings(MODEL[arm], RERANKER_SKILL_RANKER="llm")
    r = A.build_job_ranking_service_factory(s, A.TracedLlmClient(A.Llm(s.llm))).get(s)._skill_ranker

    def f(d):
        c = C.candidates(d, s)
        m = r.run(A.build_job_description_context(d, settings=s), c).mapped
        return {
            "n": len(c),
            "essential": m.essential_skills_uuids,
            "optional": m.optional_skills_uuids,
            "off_list": len(m.unmatched_essential) + len(m.unmatched_optional),
        }

    return f


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
        sys.exit()
    arms = sys.argv[1].split(",")
    A.CAP = float(sys.argv[2])
    A.JEV_CAP = 0.06
    A.OUT = H / f"resort_{'_'.join(arms)}_calls.jsonl"
    make = {}
    z = json.loads((H / "frozen_attributes.json").read_text())
    s = C.settings(RERANKER_SKILL_RANKER="llm")
    cl = {
        n: (A.Decision2(s.decision) if n == "decision" else A.Jev())
        for n in arms
        if n in ("decision", "jev")
    }
    A.warm(*cl.values())
    for a in arms:
        make[a] = A.whole(A.swap(A.service("llm"), cl[a], **z[a])) if a in cl else sorter(a)
    A.go(
        "test",
        [(i, a) for k, i in enumerate(C.TEST) for a in (arms if k % 2 else arms[::-1])],
        make,
        int(sys.argv[3]),
    )
