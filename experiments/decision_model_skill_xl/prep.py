"""Step 1-2 (local, free): Skill-XL rows -> full ads with labelled groups -> our NER and fine-tuned MiniLM.
prep.py linker              linker data files and fine-tuned MiniLM embeddings, in nel_files/
prep.py ads                 writes ads.json, checks counts against Table I of arXiv 2505.24640
prep.py classify SHARD OF   writes classified_SHARD.jsonl (the classifier's own NER and linker, top 5 matches)"""

import json
import os
import pickle
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ["CLASSIFIER_REPO"]).expanduser()
EN = REPO / "backend/nel/nel/files/en"
FILES = HERE / "nel_files"
TUNED = "tabiya/all-MiniLM-L6-v2-occupation-fine-tuned"
for part in ("ner", "nel", "shared"):
    sys.path.insert(0, str(REPO / "backend" / part))
PAPER = {"development": (55, 2689, 1776, 3957), "test": (56, 2726, 1898, 4514)}


def linker():
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    out = FILES / TUNED
    out.mkdir(parents=True, exist_ok=True)
    m = SentenceTransformer(TUNED, device="cpu")
    for f, col, name in (
        ("occupations_augmented", "occupation", "occupations"),
        ("skills", "skills", "skills"),
        ("qualifications", "qualification", "qualifications"),
    ):
        shutil.copy(EN / f"{f}.csv", FILES)
        (out / f"{name}.pkl").write_bytes(
            pickle.dumps(
                m.encode(
                    list(pd.read_csv(FILES / f"{f}.csv")[col]),
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
            )
        )


def ads():
    import pandas as pd

    esco = pd.read_csv(EN / "skills.csv", dtype=str, keep_default_na=False)
    by = dict(zip(esco.skills, esco.uuid, strict=False))
    low = {k.lower(): v for k, v in by.items()}
    out, rep = [], {}
    for split in PAPER:
        d = pd.read_csv(HERE / f"data/{split}.csv", dtype=str, keep_default_na=False)
        names = set(d.skill) - {""}
        blocks = d.ID.ne(d.ID.shift()).sum()
        assert blocks == d.ID.nunique(), "an ad's rows are not contiguous"
        for i, g in d.groupby("ID", sort=False):
            sents, prev, seen, last = [], None, set(), 0
            for r in g.itertuples():
                c = int(float(r.cluster)) if r.cluster else 0
                # rows of one sentence share its text and have rising cluster numbers; anything else starts a new sentence
                if r.sentence != prev or not c or c < last or (c, r.skill) in seen:
                    sents.append(
                        {"text": r.sentence, "relevant": r.relevant == "True", "groups": {}}
                    )
                    seen = set()
                if c:
                    sents[-1]["groups"].setdefault(c, []).append(r.skill)
                prev, last = r.sentence, c
                seen.add((c, r.skill))
            out.append(
                {
                    "id": i,
                    "split": split,
                    "subset": g.subset.iloc[0],
                    "title": g.title.iloc[0],
                    "description": "\n".join(s["text"] for s in sents),
                    "n_sentences": len(sents),
                    "groups": [
                        [by.get(x) or low.get(x.lower()) or "?" + x for x in v]
                        for s in sents
                        for v in s["groups"].values()
                    ],
                }
            )
        A = [a for a in out if a["split"] == split]
        got = (
            len(A),
            sum(a["n_sentences"] for a in A),
            sum(len(a["groups"]) for a in A),
            sum(len(k) for a in A for k in a["groups"]),
        )
        rep[split] = {
            "ads": got[0],
            "sentences": got[1],
            "groups": got[2],
            "skill_labels": got[3],
            "paper": PAPER[split],
            "distinct_skill_names": len(names),
            "names_not_in_our_esco_exact": sorted(n for n in names if n not in by),
            "names_not_in_our_esco_ignoring_case": sorted(n for n in names if n.lower() not in low),
            "ads_without_groups": sum(not a["groups"] for a in A),
        }
    (HERE / "ads.json").write_text(json.dumps(out))
    (HERE / "data_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    import numpy as np

    print(
        "words per ad",
        np.percentile([len(a["description"].split()) for a in out], [0, 50, 95, 100]),
    )


def classify(shard, of):
    import torch

    torch.set_num_threads(3)
    from nel.linker import NELLinker
    from ner.model import NERModel
    from shared.job_text import build_input_text

    ner = NERModel()
    linker = NELLinker(similarity_model=TUNED, files_path=str(FILES), from_cache=True)
    with (HERE / f"classified_{shard}.jsonl").open("w") as f:
        for k, a in enumerate(json.loads((HERE / "ads.json").read_text())):
            if k % of != shard:
                continue
            ents = ner.extract(build_input_text(a))
            links = linker.link(
                [{"text": e["surface_form"], "entity_type": e["entity_type"]} for e in ents],
                top_k=5,
            )
            for e, m in zip(ents, links, strict=False):
                e["linked_entities"] = m["matches"]
            f.write(
                json.dumps(
                    {
                        "order": k,
                        "_id": a["id"],
                        "job_id": a["id"],
                        "title": a["title"],
                        "description": a["description"],
                        "classification": {"entities": ents},
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    if sys.argv[1] == "linker":
        linker()
    elif sys.argv[1] == "ads":
        ads()
    else:
        classify(int(sys.argv[2]), int(sys.argv[3]))
