"""Step 5-6 (free, local): linking accuracy. link.py embed MODEL_KEY | link.py score
Occupations: 542 HaHu titles against the ESCO occupation labels. Skills: HOUSE and TECH test spans against the 13,896 ESCO skill labels."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = Path(os.environ["CLASSIFIER_REPO"]).expanduser()
KEY = sys.argv[2] if len(sys.argv) > 2 else ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pandas as pd

MODELS = {
    "minilm_tuned": "tabiya/all-MiniLM-L6-v2-occupation-fine-tuned",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "mpnet_tuned": "tabiya/all-mpnet-base-v2-occupation-fine-tuned",
}
F = B / "backend/nel/nel/files/en"


def rd(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


occ, sk, hahu = (
    rd(F / "occupations_augmented.csv"),
    rd(F / "skills.csv"),
    rd(B / "data/eval/redacted_hahu_test_with_id.csv"),
)


def spans(n):
    """Each distinct mention once, with every label its annotators gave. sub_span, where present, is the exact text of that label."""
    d = rd(B / f"data/eval/{n}_test_annotations.csv")
    d["text"] = np.where(d.sub_span.str.strip() != "", d.sub_span, d.span)
    known = set(sk.skills)
    low = {k.lower(): k for k in known}
    d["gold"] = d.label.map(lambda x: x if x in known else low.get(x.lower(), ""))
    miss = d[(d.gold == "") & ~d.label.isin(["LABEL NOT PRESENT", "UNDERSPECIFIED", ""])]
    g = (
        d[d.gold != ""]
        .groupby(["sentence", "text"], sort=False)
        .gold.agg(lambda v: sorted(set(v)))
        .reset_index()
    )
    return g, {
        "rows": len(d),
        "rows_without_an_esco_label": int((d.gold == "").sum()),
        "label_names_not_in_our_esco": sorted(set(miss.label)),
    }


def embed(k):
    import torch

    torch.set_num_threads(4)
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(MODELS[k], device="mps" if torch.backends.mps.is_available() else "cpu")

    def e(t):
        return m.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    np.savez(
        HERE / f"emb_{k}.npz",
        occ=e(occ.occupation),
        skills=e(sk.skills),
        hahu=e(hahu.title),
        **{n: e(spans(n)[0].text) for n in ("house", "tech")},
    )


def ranks(q, E, ids, gold, k=5):
    """top-k distinct concepts per query, as the linker does"""
    out = []
    ids = np.asarray(ids)
    for a in range(0, len(q), 256):
        S = q[a : a + 256] @ E.T
        ix = np.argsort(-S, 1, kind="stable")[:, :400]
        for r, row in enumerate(ix):
            out.append([x in gold[a + r] for x in list(dict.fromkeys(ids[row]))[:k]])
    return np.array(out)


def main():
    rng = np.random.default_rng(20261230)
    res = {"data": {}, "models": {}}
    hits = {}
    S = {n: spans(n) for n in ("house", "tech")}
    for n, (g, info) in S.items():
        res["data"][n] = info | {"mentions_scored": len(g)}
    res["data"]["hahu"] = {"titles": len(hahu)}
    for k in MODELS:
        p = HERE / f"emb_{k}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        hits[k] = {"hahu": ranks(z["hahu"], z["occ"], occ.esco_code, [{c} for c in hahu.esco_code])}
        for n, (g, _) in S.items():
            hits[k][n] = ranks(z[n], z["skills"], sk.skills, [set(v) for v in g.gold])
    grp = {"hahu": hahu.title.str.lower().str.split().str.join(" ")} | {
        n: S[n][0].sentence for n in S
    }  # resample repeated titles / sentences together
    boots = {}
    for n, g in grp.items():
        c = pd.factorize(g)[0]
        mem = [np.flatnonzero(c == j) for j in range(c.max() + 1)]
        boots[n] = [
            np.concatenate([mem[j] for j in rng.integers(0, len(mem), len(mem))])
            for _ in range(2000)
        ]

    def ci(v, n):
        return [float(x) for x in np.percentile([v[b].mean() for b in boots[n]], [2.5, 97.5])]

    for k, h in hits.items():
        res["models"][k] = {"name": MODELS[k]} | {
            n: {
                t: {"value": float(v.mean()), "ci95": ci(v, n)}
                for t, v in (("top1", x[:, 0].astype(float)), ("top5", x.any(1).astype(float)))
            }
            for n, x in h.items()
        }
    res["paired_minus_minilm_tuned"] = {
        k: {
            n: {
                t: {"value": float(d.mean()), "ci95": ci(d, n)}
                for t, d in (
                    ("top1", h[n][:, 0].astype(float) - hits["minilm_tuned"][n][:, 0]),
                    ("top5", h[n].any(1).astype(float) - hits["minilm_tuned"][n].any(1)),
                )
            }
            for n in h
        }
        for k, h in hits.items()
        if k != "minilm_tuned"
    }
    (HERE / "linking.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    embed(KEY) if sys.argv[1] == "embed" else main()
