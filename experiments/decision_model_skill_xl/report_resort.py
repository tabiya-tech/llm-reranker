"""Free. Scores the re-run on the all-mpnet-base-v2 lists next to the MiniLM runs -> results_resort.json"""

import json

import common as C
from base import HERE as H

np = C.np
T = C.TEST


def rd(p):
    return [r for r in map(json.loads, open(p)) if "error" not in r]


L = json.loads((H / "lists.json").read_text())
new = {}
for p in H.glob("resort_*_calls.jsonl"):
    for r in rd(p):
        new.setdefault(r["arm"], {})[r["i"]] = r
old = {}
for r in rd(H / "calls.jsonl") + rd(H / "jev_calls.jsonl"):
    old.setdefault({"decision:evidence_strict": "decision"}.get(r["arm"], r["arm"]), {})[r["i"]] = r
at = rd(H / "whole_job_calls.jsonl")
old["flash25"] = {r["i"]: r for r in at if r["arm"] == "llm"}
ATT = {r["i"]: r for r in at if r["split"] == "test" and r["arm"] in ("llm", "llmA")}


def u(x):
    return x.rsplit("/", 1)[1] if "/" in x else x


def keep(r):
    return [u(x) for x in r["essential"] + r["optional"]]


def usd(r, p=None):
    return sum(
        q["in"] * 0.021 / 1e6 if q["served_by"].startswith("jev") else C.cost(q)
        for q in r["requests"]
        if q["ok"] and (p is None or q.get("purpose") == p)
    )


def last(r, p):
    return next(q["s"] for q in reversed(r["requests"]) if q["ok"] and q.get("purpose") == p)


def P(v):
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


N = {
    "decision": "Decision 2",
    "flash": "3.5 Flash",
    "flash25": "2.5 Flash",
    "lite": "3.5 Flash-Lite",
    "jev": "Jev",
}
res = {
    "sorting": {},
    "keep_every_skill": {
        k: C.score(T, {i: [x["uuid"] for x in L[k][i]] for i in T})
        for k in ("minilm_tuned", "mpnet")
    },
    "whole_job": {},
}


def cn(k, IDS):
    return np.array([C.counts(i, k[i]) for i in IDS])


K = {}
for a, n in N.items():
    R = new[a]
    assert len(R) == 56, (a, len(R))
    K[a] = {i: keep(R[i]) for i in T}
    ko = {i: keep(r) for i, r in old[a].items() if i in T}
    IDS = [i for i in T if i in ko]
    ix = C.boot_idx(len(IDS))
    x, y = cn(K[a], IDS), cn(ko, IDS)
    q = [z for r in R.values() for z in r["requests"] if z.get("purpose") == "skill_ranker"]
    whole = a in ("decision", "jev")
    s = [R[i]["timings"]["llm1_s"] if whole else last(R[i], "skill_ranker") for i in T]
    c = [usd(R[i], "skill_ranker") for i in T]
    res["sorting"][n] = C.score(T, K[a]) | {
        "minilm": C.score(IDS, ko) | {"ads": len(IDS)},
        "mpnet_on_those_ads": C.score(IDS, K[a]),
        "f1_change_same_ads": {
            "value": C.prf(x)[2] - C.prf(y)[2],
            "ci95": P([C.prf(x[j])[2] - C.prf(y[j])[2] for j in ix]),
        },
        "usd_per_1000": 1000 * float(np.mean(c)),
        "median_s": float(np.median(s)),
        "ads_rejected": sum(any(z.get("schema_rejected") for z in R[i]["requests"]) for i in T),
        "failed_requests": [sum(not z["ok"] for z in q), len(q)],
        "other_failures": sum(not z["ok"] and not z.get("schema_rejected") for z in q),
        "essential_per_ad": float(np.mean([len(R[i]["essential"]) for i in T])),
        "served_by": sorted({z["served_by"] for z in q if z["ok"]}),
    }
    if whole:
        tot = [R[i]["timings"]["total_s"] for i in T]
        w = [usd(R[i]) for i in T]
        how = "measured"
    else:
        tot = [max(t, last(ATT[i], "job_attributes")) for i, t in zip(T, s, strict=False)]
        w = [z + usd(ATT[i], "job_attributes") for i, z in zip(T, c, strict=False)]
        how = "sorting + saved 2.5 Flash attributes; time is the slower of the two"
    res["whole_job"][n] = {
        "usd_per_1000": 1000 * float(np.mean(w)),
        "median_s": float(np.median(tot)),
        "slowest_s": float(max(tot)),
        "how": how,
    }
ix = C.boot_idx(56)
f = {a: np.array([C.prf(cn(K[a], T)[j])[2] for j in ix]) for a in N}
F = {a: C.prf(cn(K[a], T))[2] for a in N}
res["f1_differences"] = {
    f"{N[a]} minus {N[b]}": {"value": F[a] - F[b], "ci95": P(f[a] - f[b])}
    for n, a in enumerate(N)
    for b in list(N)[n + 1 :]
}
rej = {
    a: {i for i in T if any(z.get("schema_rejected") for z in new[a][i]["requests"])}
    for a in ("flash", "flash25", "lite")
}
ln = {i: len(L["mpnet"][i]) for i in T}
R = set.union(*rej.values())
res["rejections"] = {
    "ads_any": len(R),
    "same_ads": rej["flash"] == rej["flash25"] == rej["lite"],
    "shortest_rejected": min(ln[i] for i in R),
    "longest_accepted": max(ln[i] for i in T if i not in R),
}
am = {
    i: (r["attributes"], r["activities"])
    for i, r in ((r["i"], r) for r in at if r["split"] == "test" and r["arm"] == "decision")
}
aj = {
    r["i"]: (r["attributes"], r["activities"])
    for r in at
    if r["split"] == "test" and r["arm"] == "jev"
}
res["attributes_same_as_saved_run"] = {
    n: float(np.mean([(new[a][i]["attributes"], new[a][i]["activities"]) == m[i] for i in T]))
    for a, n, m in (("decision", "Decision 2", am), ("jev", "Jev", aj))
}
al = [r for p in H.glob("resort_*_calls.jsonl") for r in map(json.loads, open(p))]
res["spend_usd"] = {
    "google": sum(
        C.cost(q)
        for r in al
        for q in r["requests"]
        if q["ok"] and not q["served_by"].startswith("jev")
    ),
    "typesafe": sum(
        q["in"] * 0.021 / 1e6
        for r in al
        for q in r["requests"]
        if q["ok"] and q["served_by"].startswith("jev")
    ),
}
(H / "results_resort.json").write_text(json.dumps(res, indent=1))


def g(x):
    return "%.1f (%.1f-%.1f)" % tuple(100 * v for v in [x["value"], *x["ci95"]])


for n, x in res["sorting"].items():
    print(
        n,
        "F1",
        g(x["f1"]),
        "P",
        g(x["precision"]),
        "R",
        g(x["recall"]),
        "| MiniLM",
        x["minilm"]["ads"],
        "ads F1",
        g(x["minilm"]["f1"]),
        "-> mpnet same ads",
        g(x["mpnet_on_those_ads"]["f1"]),
        "change",
        g(x["f1_change_same_ads"]),
        "| $%.2f %.2fs rej %d fail %s other %d ess %.1f kept %.1f"
        % (
            x["usd_per_1000"],
            x["median_s"],
            x["ads_rejected"],
            x["failed_requests"],
            x["other_failures"],
            x["essential_per_ad"],
            x["kept_per_ad"],
        ),
        x["served_by"],
    )
print("keep all", {k: g(v["f1"]) for k, v in res["keep_every_skill"].items()})
[print(k, v) for k, v in res["whole_job"].items()]
[print(k, g(v)) for k, v in res["f1_differences"].items()]
print(res["rejections"], res["attributes_same_as_saved_run"], res["spend_usd"])
