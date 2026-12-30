"""Scores everything -> results.json. No API calls."""

import collections
import json

import common as C

np = C.np
W = "decision:" + json.loads((C.HERE / "frozen.json").read_text())["decision_wording"]
D = C.docs()
s = C.settings()
rows = C.saved()
jev = [json.loads(line) for line in open(C.HERE / "jev_calls.jsonl")]
JP = 0.021
by = collections.defaultdict(dict)
for r in rows + jev:
    if "error" not in r:
        by[r["arm"]][r["i"]] = r
N = {i: len(C.candidates(D[i], s)) for i in C.TEST + C.PRACTICE}
allk = {i: [c.esco_uuid for c in C.candidates(D[i], s)] for i in C.TEST + C.PRACTICE}


def sec(r):
    return r.get("seconds") or next(
        q["s"] for q in reversed(r["requests"]) if q["ok"]
    )  # the call that answered


def usd(r):
    return (
        sum(q.get("in", 0) for q in r["requests"]) * JP / 1e6 if r["arm"] == "jev" else C.spent([r])
    )


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def mean_ci(v, n):
    v = np.asarray(v, float)
    return {
        "value": float(v.mean()),
        "ci95": [float(x) for x in np.percentile(v[C.boot_idx(n)].mean(1), [2.5, 97.5])],
    }


ARMS = {"Decision 2": W, "3.5 Flash-Lite": "lite", "3.5 Flash": "flash", "Jev": "jev"}
res = {"decision_wording": W, "splits": {}}
for split, ids in (("test", C.TEST), ("practice", C.PRACTICE)):
    o = res["splits"][split] = {"keep every skill": C.score(ids, allk)}
    at = [by["attrs"][i] for i in ids]
    F = np.array(
        [C.counts(i, by["flash"][i]["essential"] + by["flash"][i]["optional"]) for i in ids]
    )
    ix = C.boot_idx(len(ids))
    o["job attributes"] = {
        "usd_per_1000": 1000 * float(np.mean([usd(r) for r in at])),
        "median_s": float(np.median([sec(r) for r in at])),
        "served_by": sorted({q["served_by"] for r in at for q in r["requests"] if q["ok"]}),
        "failed_requests": [
            sum(not q["ok"] for r in at for q in r["requests"]),
            sum(len(r["requests"]) for r in at),
        ],
    }
    for name, a in ARMS.items():
        R = [by[a][i] for i in ids]
        kept = {i: by[a][i]["essential"] + by[a][i]["optional"] for i in ids}
        q = [z for r in rows + jev if r["arm"] == a and r["split"] == split for z in r["requests"]]
        c = np.array([C.counts(i, kept[i]) for i in ids])
        step = 1000 * float(np.mean([usd(r) for r in R]))
        d = np.array([np.subtract(C.prf(c[j]), C.prf(F[j])) for j in ix])
        o[name] = C.score(ids, kept) | {
            "essential_overlap_with_flash": mean_ci(
                [jac(by[a][i]["essential"], by["flash"][i]["essential"]) for i in ids], len(ids)
            ),
            "essential_per_ad": float(np.mean([len(r["essential"]) for r in R])),
            "optional_per_ad": float(np.mean([len(r["optional"]) for r in R])),
            "minus_flash": {
                k: {
                    "value": float(C.prf(c)[n] - C.prf(F)[n]),
                    "ci95": [float(x) for x in np.percentile(d[:, n], [2.5, 97.5])],
                }
                for n, k in enumerate(("precision", "recall", "f1"))
            },
            "essential_only": C.score(ids, {i: by[a][i]["essential"] for i in ids}),
            "usd_per_1000_sorting": step,
            "usd_per_1000_whole_jobs": step + o["job attributes"]["usd_per_1000"],
            "median_s_sorting": float(np.median([sec(r) for r in R])),
            "median_s_whole_job": float(
                np.median([max(sec(r), sec(t)) for r, t in zip(R, at, strict=False)])
            ),
            "failed_requests": [sum(not z["ok"] for z in q), len(q)],
            "failed_requests_pct": 100 * sum(not z["ok"] for z in q) / len(q),
            "ads_unanswered": sum(i not in by[a] for i in ids),
            "failed_kinds": dict(
                collections.Counter(
                    "schema rejected (400)" if z.get("schema_rejected") else z["error"][:60]
                    for z in q
                    if not z["ok"]
                )
            ),
            "ads_whose_first_request_was_rejected": sum(not r["requests"][0]["ok"] for r in R),
            "served_by": sorted({z["served_by"] for z in q if z["ok"]}),
            "off_list_labels": sum(r.get("off_list", 0) for r in R),
        }
rej = {
    r["i"]
    for r in by["flash"].values()
    if r["split"] == "test" and any(z.get("schema_rejected") for z in r["requests"])
}
res["long_lists"] = {
    "test_ads_rejected": len(rej),
    "shortest_rejected": min(N[i] for i in rej),
    "longest_accepted": max(N[i] for i in C.TEST if i not in rej),
}
res["spend_usd"] = {"google_recorded": C.spent(rows), "typesafe_recorded": sum(usd(r) for r in jev)}
for f, k in (("data_check", "data"), ("fit", "fit"), ("linking", "linking")):
    p = C.HERE / f"{f}.json"
    res[k] = json.loads(p.read_text()) if p.exists() else None
(C.HERE / "results.json").write_text(json.dumps(res, indent=1))
for sp, o in res["splits"].items():
    print("==", sp, "attrs", {k: v for k, v in o["job attributes"].items()})
    for n, x in o.items():
        if "f1" not in x:
            continue

        def f(k, y=x):
            return "%.1f (%.1f-%.1f)" % tuple(100 * v for v in [y[k]["value"], *y[k]["ci95"]])

        print(
            n,
            "| P",
            f("precision"),
            "R",
            f("recall"),
            "F1",
            f("f1"),
            "kept %.1f" % x["kept_per_ad"],
            end=" ",
        )
        if "minus_flash" in x:
            print(
                "| ess",
                f("essential_overlap_with_flash"),
                "ess/opt %.1f/%.1f" % (x["essential_per_ad"], x["optional_per_ad"]),
                "| dF1",
                f("f1", x["minus_flash"]),
                "| essP/R/F1",
                *(f(k, x["essential_only"]) for k in ("precision", "recall", "f1")),
                "| $%.2f/$%.2f" % (x["usd_per_1000_sorting"], x["usd_per_1000_whole_jobs"]),
                "| s %.2f/%.1f" % (x["median_s_sorting"], x["median_s_whole_job"]),
                "| fail",
                x["failed_requests"],
                x["failed_kinds"],
                x["served_by"],
                x["off_list_labels"],
                end="",
            )
        print()
print(res["long_lists"], res["spend_usd"])
