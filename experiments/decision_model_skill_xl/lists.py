"""Free and local. Skill lists per linker, through the reranker's own candidate code.
  lists.py freeze    picks each mpnet floor on the 10 practice ads and writes frozen_floors.json
  lists.py report    56 test ads -> lists.json, results_lists.json
Rule, fixed before any test number: 0.60 lets MiniLM keep some share of the practice groups it reaches with no floor; each mpnet
model gets the highest floor (steps of .01) that keeps at least that share."""

import copy
import json
import sys

import common as C
from base import HERE as H

np = C.np
KEYS = ["minilm_tuned", "mpnet", "mpnet_tuned"]
L = {k: json.loads((H / f"linked_{k}.json").read_text()) for k in KEYS}
D = C.docs()
IDS = C.PRACTICE + C.TEST


def relinked(i, k):
    d = copy.deepcopy(D[i])
    for e in d["classification"]["entities"]:
        if e["entity_type"] == "skill":
            e["linked_entities"] = [
                {
                    "similarity_score": s,
                    "taxonomy": "esco",
                    "label": label,
                    "uri": f"http://data.europa.eu/esco/skill/{u}",
                }
                for u, label, s in L[k]["skill"][e["surface_form"]]
            ]
    return d


def official(k, floor, ids):
    s = C.settings(CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY=str(floor))
    return {i: C.candidates(relinked(i, k), s) for i in ids}


def at(full, floor, ids):
    return {i: [c.esco_uuid for c in full[i] if c.similarity_score >= floor] for i in ids}


def rec(ids, x):
    return C.prf([C.counts(i, x[i]) for i in ids])


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        P = C.PRACTICE
        full = {k: official(k, 0.0, P) for k in KEYS}
        r0 = {k: rec(P, at(full[k], 0, P))[1] for k in KEYS}
        share = rec(P, at(full["minilm_tuned"], 0.60, P))[1] / r0["minilm_tuned"]
        print("MiniLM keeps %.3f of reachable practice groups at 0.60" % share)
        fl = {"minilm_tuned": 0.60}
        for k in KEYS:
            for f in np.arange(0, 0.91, 0.01).round(2):
                x = at(full[k], f, P)
                p, r, _ = rec(P, x)
                if k != "minilm_tuned" and r >= share * r0[k] - 1e-9:
                    fl[k] = float(f)
                if round(f * 100) % 5 == 0 and f >= 0.3 and f <= 0.8:
                    print(
                        k,
                        f,
                        "reached %.3f precision %.3f median %.0f"
                        % (r, p, np.median([len(v) for v in x.values()])),
                    )
        assert not (H / "frozen_floors.json").exists()
        (H / "frozen_floors.json").write_text(json.dumps(fl))
        print(fl)
        sys.exit()
    fl = json.loads((H / "frozen_floors.json").read_text())
    T = C.TEST
    full = {k: official(k, 0.0, IDS) for k in KEYS}
    res = {
        "floors": fl,
        "test": {},
        "test_no_floor": {},
        "practice": {},
        "test_floor_sweep_not_used_to_choose": {},
    }
    lists = {}
    ix = C.boot_idx(len(T))

    def cnt(x):
        return np.array([C.counts(i, x[i]) for i in T])

    base = cnt(at(full["minilm_tuned"], 0.60, T))

    def describe(ids, x):
        n = np.array([len(x[i]) for i in ids])
        s = C.score(ids, x)
        return {
            "groups_reached": s["recall"],
            "precision_keep_all": s["precision"],
            "f1_keep_all": s["f1"],
            "median": float(np.median(n)),
            "mean": float(n.mean()),
            "max": int(n.max()),
            "min": int(n.min()),
            "ads_108_or_more": int((n >= 108).sum()),
            "ads_124_or_more": int((n >= 124).sum()),
            "ads_150_or_more": int((n >= 150).sum()),
        }

    for k in KEYS:
        x = at(full[k], fl[k], IDS)
        o = official(k, fl[k], IDS)
        assert all(set(x[i]) == {c.esco_uuid for c in o[i]} for i in IDS)
        lists[k] = {
            i: [{"uuid": c.esco_uuid, "label": c.label, "score": c.similarity_score} for c in o[i]]
            for i in IDS
        }
        res["test"][k] = describe(T, x)
        res["practice"][k] = describe(C.PRACTICE, x)
        res["test_no_floor"][k] = describe(T, at(full[k], 0, IDS))
        c = cnt(x)
        d = np.array([C.prf(c[j])[1] - C.prf(base[j])[1] for j in ix])
        res["test"][k]["groups_reached_minus_minilm"] = {
            "value": C.prf(c)[1] - C.prf(base)[1],
            "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])],
        }
        res["test_floor_sweep_not_used_to_choose"][k] = {
            f"{f:.2f}": (
                lambda y: {
                    "groups_reached": rec(T, y)[1],
                    "precision": rec(T, y)[0],
                    "median": float(np.median([len(y[i]) for i in T])),
                    "mean": float(np.mean([len(y[i]) for i in T])),
                }
            )(at(full[k], f, T))
            for f in np.arange(0.40, 0.81, 0.05)
        }
    m = {i: {c["uuid"] for c in lists["minilm_tuned"][i]} for i in T}
    g = {i: {c["uuid"] for c in lists["mpnet"][i]} for i in T}
    res["mpnet_lists_new_skills_share"] = sum(len(g[i] - m[i]) for i in T) / sum(
        len(g[i]) for i in T
    )
    (H / "lists.json").write_text(json.dumps(lists))
    (H / "results_lists.json").write_text(json.dumps(res, indent=1))
    for n in ("practice", "test", "test_no_floor"):
        for k, v in res[n].items():
            print(
                n,
                k,
                "reached %.3f (%.3f-%.3f)"
                % (v["groups_reached"]["value"], *v["groups_reached"]["ci95"]),
                "prec %.3f f1 %.3f" % (v["precision_keep_all"]["value"], v["f1_keep_all"]["value"]),
                {a: b for a, b in v.items() if not isinstance(b, dict)},
                v.get("groups_reached_minus_minilm", ""),
            )
    for k, v in res["test_floor_sweep_not_used_to_choose"].items():
        print(
            k,
            {
                a: (
                    round(b["groups_reached"], 3),
                    round(b["precision"], 3),
                    b["median"],
                    round(b["mean"]),
                )
                for a, b in v.items()
            },
        )
    print({k: v for k, v in res.items() if k.startswith(("mpnet_", "attr"))})
