"""Step 2 (free): how many labelled groups reach our lists; the keep-every-skill reference."""

import json

import common as C
import numpy as np

D = C.docs()
assert set(D) == set(C.AD)
out = {}
allsplit = {"development": C._dev, "test": C.TEST, "practice10": C.PRACTICE}


def lists(**env):
    s = C.settings(**env)
    return {i: [c.esco_uuid for c in C.candidates(D[i], s)] for i in D}


main = lists(CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY="0.60")
noth = lists(CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY="0.0")
C.settings(CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY="0.60")
for n, ids in allsplit.items():
    q = np.array([len(main[i]) for i in ids])
    keep = C.score(ids, main)
    out[n] = {
        "ads": len(ids),
        "candidates": {
            "median": float(np.median(q)),
            "mean": float(q.mean()),
            "min": int(q.min()),
            "max": int(q.max()),
        },
        "keep_every_skill": keep,
        "groups_reached_no_similarity_floor": C.score(ids, noth)["recall"]["value"],
        "skill_mentions_found_per_ad": float(
            np.mean(
                [
                    sum(e["entity_type"] == "skill" for e in D[i]["classification"]["entities"])
                    for i in ids
                ]
            )
        ),
    }
(C.HERE / "fit.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
