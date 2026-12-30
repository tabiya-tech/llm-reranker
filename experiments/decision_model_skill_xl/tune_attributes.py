"""Practice ads only: pick each model's attribute wording, activity wording and cut-off by agreement with today's LLM (both runs)."""

import collections
import json
import sys

import common  # noqa: F401  sets the environment first
import numpy as np
from base import HERE as H
from decision_attributes import pick_activities

by = collections.defaultdict(dict)
for r in map(json.loads, (H / "whole_job_calls.jsonl").open()):
    if r["split"] == "practice" and "error" not in r:
        by[r["arm"]][r["i"]] = r
IDS = sorted(by["llmA"])
REF = ("llmA", "llmB")
A = list(by["llmA"][IDS[0]]["attributes"])


def match(x, a):
    return (
        np.mean(
            [[by[x][i]["attributes"][k] == by[r][i]["attributes"].get(k) for i in IDS] for r in REF]
        )
        if a is None
        else None
    )


def per(x):
    return [
        float(
            np.mean(
                [
                    by[x][i]["attributes"][k] == by[r][i]["attributes"].get(k)
                    for r in REF
                    for i in IDS
                ]
            )
        )
        for k in A
    ]


def f1(got):
    v = []
    for r in REF:
        tp = sum(len(set(got[i]) & set(by[r][i]["activities"])) for i in IDS)
        v.append(
            2 * tp / (sum(len(got[i]) for i in IDS) + sum(len(by[r][i]["activities"]) for i in IDS))
        )
    return float(np.mean(v))


print(
    "LLM with itself: attributes",
    [
        np.mean(
            [by["llmA"][i]["attributes"].get(k) == by["llmB"][i]["attributes"].get(k) for i in IDS]
        ).round(2)
        for k in A
    ],
    "activities F1 %.3f"
    % (
        2
        * sum(len(set(by["llmA"][i]["activities"]) & set(by["llmB"][i]["activities"])) for i in IDS)
        / sum(len(by[r][i]["activities"]) for r in REF for i in IDS)
    ),
    "per ad %.1f" % np.mean([len(by[r][i]["activities"]) for r in REF for i in IDS]),
)
for k in A:
    print(
        "  ",
        k,
        *[dict(collections.Counter(by[x][i]["attributes"].get(k) for i in IDS)) for x in by],
    )
print(list(by))
out = {}
for m in ("decision", "jev"):
    at, ac, reps = {}, {}, collections.defaultdict(list)
    for w in ("plain+top", "guided+main", "spelled+top"):
        x = f"{m}:{w}"
        p = {i: json.loads(by[x][i]["raw"])["p_yes"] for i in IDS}
        at[w.split("+")[0]] = per(x)
        for c in np.arange(0.05, 0.96, 0.05):
            k = (w.split("+")[1], round(float(c), 2))
            reps[k].append(f1({i: pick_activities(p[i], c) for i in IDS}))
            ac[k] = float(np.mean(reps[k]))  # a wording asked twice counts as its mean
        print(
            m,
            w,
            "attributes",
            np.round(at[w.split("+")[0]], 2),
            "mean %.3f" % np.mean(per(x)),
            "| activities F1 by cut",
            {c: round(v, 3) for (n, c), v in ac.items() if n == w.split("+")[1]},
        )
    a = max(at, key=lambda k: np.mean(at[k]))
    best = max(ac.values())
    (n, c) = sorted([k for k, v in ac.items() if v == best])[
        len([k for k, v in ac.items() if v == best]) // 2
    ]
    out[m] = {"attr": a, "activity": n, "cut": c}
print(json.dumps(out))
Z = H / "frozen_attributes.json"
if "--freeze" in sys.argv:
    assert not Z.exists()
    Z.write_text(json.dumps(out))
