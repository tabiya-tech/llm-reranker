"""Scores whole_job_calls.jsonl -> results_attributes.json. No API calls.
There are no true labels for these fields: every figure is agreement with today's LLM. Each arm is compared with both LLM runs and averaged."""

import collections
import json

import common as C
from base import HERE as H

from app.job_ranking.job_attributes.repository import JobAttributesRepository

np = C.np
IDS = C.TEST
by = collections.defaultdict(dict)
rows = [json.loads(x) for x in (H / "whole_job_calls.jsonl").open()]
for r in rows:
    if r["split"] == "test" and "error" not in r:
        by[r["arm"]][r["i"]] = r
A = {**by["llmA"], **by["llm"]}
B = by["llmB"]
REF = (A, B)
T20 = sorted(by["llm"])
assert len(A) == len(B) == 56
SCH = json.loads((H.parents[1] / "resources/en/job_attributes_reduced.json").read_text())[
    "attributes"
]
ATTR = [a["name"] for a in SCH]
ORD = {a["name"]: [x["id"] for x in a["levels"]] for a in SCH if a["type"] == "ordered"}
names = {
    w.wa_element_id: w.wa_element_name_simplified
    for w in JobAttributesRepository().load_onet_work_activities(C.settings())
}
IX = C.boot_idx(56)


def ci(f):
    return [float(x) for x in np.nanpercentile([f(j) for j in IX[:2000]], [2.5, 97.5])]


def compare(arm, refs):
    """arm: ad -> {attributes, activities}, or a list with one such map per reference"""
    arms = arm if isinstance(arm, list) else [arm] * len(refs)
    M = np.array(
        [
            [[a[i]["attributes"].get(k) == r[i]["attributes"].get(k) for k in ATTR] for i in IDS]
            for a, r in zip(arms, refs, strict=False)
        ],
        float,
    ).mean(0)
    o = {}
    o["attributes_same"] = {k: float(M[:, n].mean()) for n, k in enumerate(ATTR)}
    o["attributes_overall"] = float(M.mean())
    o["attributes_overall_ci95"] = ci(lambda j: M[j].mean())
    o["one_level_off"] = {
        k: float(
            np.mean(
                [
                    abs(L.index(a[i]["attributes"][k]) - L.index(r[i]["attributes"][k])) == 1
                    for a, r in zip(arms, refs, strict=False)
                    for i in IDS
                ]
            )
        )
        for k, L in ORD.items()
    }
    o["two_or_more_off"] = {
        k: float(
            np.mean(
                [
                    abs(L.index(a[i]["attributes"][k]) - L.index(r[i]["attributes"][k])) > 1
                    for a, r in zip(arms, refs, strict=False)
                    for i in IDS
                ]
            )
        )
        for k, L in ORD.items()
    }
    o["all_four_same"] = float(
        np.mean(
            [
                all(a[i]["attributes"][k] == r[i]["attributes"][k] for k in ATTR)
                for a, r in zip(arms, refs, strict=False)
                for i in IDS
            ]
        )
    )
    c = np.array(
        [
            [
                (
                    len(set(a[i]["activities"]) & set(r[i]["activities"])),
                    len(a[i]["activities"]),
                    len(r[i]["activities"]),
                )
                for i in IDS
            ]
            for a, r in zip(arms, refs, strict=False)
        ],
        float,
    )

    def prf(j=slice(None)):
        v = []
        for x in c:
            t, g, w = x[j].sum(0)
            v.append((t / g, t / w, 2 * t / (g + w)))
        return np.mean(v, 0)

    o["activities"] = dict(zip(("precision", "recall", "f1"), map(float, prf()), strict=False)) | {
        "f1_ci95": ci(lambda j: prf(j)[2]),
        "per_ad": float(np.mean([len(a[i]["activities"]) for a in arms for i in IDS])),
    }
    return o


def common_of(r):
    """always the most common answer in the other LLM run"""
    k = round(np.mean([len(r[i]["activities"]) for i in IDS]))
    lv = {
        a: collections.Counter(r[i]["attributes"][a] for i in IDS).most_common(1)[0][0]
        for a in ATTR
    }
    wa = [
        w for w, _ in collections.Counter(w for i in IDS for w in r[i]["activities"]).most_common(k)
    ]
    return {i: {"attributes": lv, "activities": wa} for i in IDS}


res = {
    "agreement": {
        "llm_vs_itself": compare([A], [B]),
        "decision": compare(by["decision"], REF),
        "jev": compare(by["jev"], REF),
        "always_most_common": compare([common_of(B), common_of(A)], REF),
    }
}
a, b = compare([A], [B]), compare([B], [A])
res["agreement"]["llm_vs_itself"]["activities"].update(
    {k: (a["activities"][k] + b["activities"][k]) / 2 for k in ("precision", "recall")}
)


def rate(r, m=0.021):
    return sum(
        (q["in"] * m / 1e6 if q["served_by"].startswith("jev") else C.cost(q))
        for q in r["requests"]
        if q["ok"]
    )


def cost(r, p, m=0.021):
    return sum(
        (q["in"] * m / 1e6 if q["served_by"].startswith("jev") else C.cost(q))
        for q in r["requests"]
        if q["ok"] and q["purpose"] == p
    )


def ops(arm, ids):
    R = [by[arm][i] for i in ids]
    q = [z for r in R for z in r["requests"]]
    o = {
        "ads": len(ids),
        "usd_per_1000": 1000 * np.mean([rate(r) for r in R]),
        "usd_per_1000_sorting": 1000 * np.mean([cost(r, "skill_ranker") for r in R]),
        "usd_per_1000_attributes": 1000 * np.mean([cost(r, "job_attributes") for r in R]),
        "median_s": np.median([r["timings"]["total_s"] for r in R]),
        "slowest_s": max(r["timings"]["total_s"] for r in R),
        "median_s_sorting": np.median([r["timings"]["llm1_s"] for r in R]),
        "median_s_attributes": np.median([r["timings"]["llm2_s"] for r in R]),
        "failed_requests": [sum(not z["ok"] for z in q), len(q)],
        "ads_with_rejected_list": sum(
            any(z.get("schema_rejected") for z in r["requests"]) for r in R
        ),
    }
    if arm == "jev":
        o["usd_per_1000_from_2027"] = 1000 * np.mean([rate(r, 0.042) for r in R])
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in o.items()}


res["whole_job"] = {
    "same_20_ads": {k: ops(k, T20) for k in ("llm", "decision", "jev")},
    "all_56_ads": {k: ops(k, IDS) for k in ("decision", "jev")},
}
# sorting: do last night's saved answers come back?
old = {r["i"]: r for r in C.saved() if r["arm"] == "decision:evidence_strict"}
oj = {r["i"]: r for r in map(json.loads, open(H / "jev_calls.jsonl"))}
D = C.docs()
s = C.settings()
res["sorting_repeat"] = {}
for arm, o in (("decision", old), ("jev", oj)):
    U = {i: {c.uri: c.esco_uuid for c in C.candidates(D[i], s)} for i in IDS}
    n = d = 0
    kept = {}
    for i in IDS:
        x = by[arm][i]
        g = {u: "e" for u in o[i]["essential"]} | {u: "o" for u in o[i]["optional"]}
        h = {U[i][u]: "e" for u in x["essential"]} | {U[i][u]: "o" for u in x["optional"]}
        kept[i] = list(h)
        n += sum(g.get(u) == h.get(u) for u in U[i].values())
        d += len(U[i])
    res["sorting_repeat"][arm] = {
        "same_label": n / d,
        "f1_now": C.score(IDS, kept)["f1"]["value"],
        "f1_saved": C.score(IDS, {i: o[i]["essential"] + o[i]["optional"] for i in IDS})["f1"][
            "value"
        ],
    }
res["levels_chosen"] = {
    k: {
        n: dict(collections.Counter(m[i]["attributes"][k] for i in IDS))
        for n, m in (
            ("llm run 1", A),
            ("llm run 2", B),
            ("decision", by["decision"]),
            ("jev", by["jev"]),
        )
    }
    for k in ATTR
}
W = {
    n: collections.Counter(w for i in IDS for w in m[i]["activities"])
    for n, m in (("llm", A), ("decision", by["decision"]), ("jev", by["jev"]))
}
res["activities_most_over_and_under"] = {
    n: {
        names[w]: [W["llm"][w], W[n][w]]
        for w in sorted(names, key=lambda w: W[n][w] - W["llm"][w])[:4]
        + sorted(names, key=lambda w: W["llm"][w] - W[n][w])[:4]
    }
    for n in ("decision", "jev")
}
res["spend_usd"] = {
    "google_recorded": sum(
        C.cost(q)
        for r in rows
        for q in r["requests"]
        if q["ok"] and not q["served_by"].startswith("jev")
    ),
    "typesafe_recorded": sum(
        q["in"] * 0.021 / 1e6
        for r in rows
        for q in r["requests"]
        if q["ok"] and q["served_by"].startswith("jev")
    ),
}
res["served_by"] = {
    k: sorted({q["served_by"] for r in m.values() for q in r["requests"] if q["ok"]})
    for k, m in by.items()
}
res["summary_text_kept"] = {
    k: sum(by[k][i]["summary_len"] > 0 for i in by[k]) for k in ("decision", "jev", "llm")
}
(H / "results_attributes.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
