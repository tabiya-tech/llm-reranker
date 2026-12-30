"""Shared: settings, ads, candidate lists, scoring. No API calls."""

import json
import os

import numpy as np
from base import HERE  # first: sets the environment app.config reads

from app.config import Settings
from utils.classifier_linked_entities import extract_esco_skill_candidates

# USD per 1M tokens in/out: Vertex AI list prices, global region, read 2026-12-30. 3.6 Flash is the December promotional price.
PRICE = {
    "gemini-decision-2": (0.10, 0),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.0),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-2.5-flash": (0.30, 2.50),
}
CALLS = HERE / "calls.jsonl"
SEED = 20261230
ADS = json.loads((HERE / "ads.json").read_text())
AD = {a["id"]: a for a in ADS}
_dev = [a["id"] for a in ADS if a["split"] == "development"]
PRACTICE = [
    _dev[i] for i in sorted(np.random.default_rng(SEED).choice(len(_dev), 10, replace=False))
]
TEST = [a["id"] for a in ADS if a["split"] == "test"]


def settings(model="gemini-2.5-flash", **env):
    os.environ.update(RERANKER_LLM_MODEL=model, **env)
    return Settings.from_env()


def docs():
    return {
        d["job_id"]: d for f in HERE.glob("classified_?.jsonl") for d in map(json.loads, f.open())
    }


def candidates(doc, s):
    return extract_esco_skill_candidates(doc, s)


def counts(i, kept):
    """kept right, kept, groups found, groups"""
    g = AD[i]["groups"]
    lab = {u for x in g for u in x}
    k = set(kept)
    return len(k & lab), len(k), sum(bool(k & set(x)) for x in g), len(g)


def prf(c):
    a, b, d, e = np.asarray(c, float).reshape(-1, 4).sum(0)
    p = a / b if b else 0.0
    r = d / e if e else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def boot_idx(n, B=5000):
    return np.random.default_rng(SEED).integers(0, n, (B, n))


def score(ids, kept):
    c = np.array([counts(i, kept[i]) for i in ids])
    b = np.array([prf(c[j]) for j in boot_idx(len(ids))])
    return {
        k: {"value": float(v), "ci95": [float(x) for x in np.percentile(b[:, n], [2.5, 97.5])]}
        for n, (k, v) in enumerate(zip(("precision", "recall", "f1"), prf(c), strict=False))
    } | {"kept_per_ad": float(c[:, 1].mean())}


def price(m):
    return next(
        (PRICE[k] for k in sorted(PRICE, key=len, reverse=True) if (m or "").startswith(k)),
        (1.50, 9.0),
    )  # unknown: dearest


def cost(q):
    p = price(q.get("served_by"))
    return (q.get("in", 0) * p[0] + q.get("out", 0) * p[1]) / 1e6


def saved():
    return [json.loads(line) for line in CALLS.open()] if CALLS.exists() else []


def spent(rows):
    return sum(cost(q) for r in rows for q in r["requests"])
