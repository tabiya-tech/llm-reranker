"""Free and local. relink.py MODEL_KEY: links the saved skill phrases of all ads to the 13,896 ESCO skills with another embedding
model, as the classifier's linker does (cosine, 50 best rows, 5 distinct skills). Writes linked_MODEL_KEY.json: phrase -> [[uuid, label,
score] x5]. The skill embeddings come from `link.py embed MODEL_KEY`."""

import json
import sys

import numpy as np
import torch
from link import HERE, MODELS, sk
from sentence_transformers import SentenceTransformer

key = sys.argv[1]
torch.set_num_threads(3)
docs = [json.loads(x) for p in sorted(HERE.glob("classified_?.jsonl")) for x in p.open()]
phrases = sorted(
    {
        e["surface_form"]
        for d in docs
        for e in d["classification"]["entities"]
        if e["entity_type"] == "skill"
    }
)
model = SentenceTransformer(
    MODELS[key], device="mps" if torch.backends.mps.is_available() else "cpu"
)
q = model.encode(phrases, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
scores, rows = torch.topk(
    torch.from_numpy(q) @ torch.from_numpy(np.load(HERE / f"emb_{key}.npz")["skills"]).T, 50, dim=1
)
uuids, labels = sk.uuid.to_numpy(), sk.skills.to_numpy()
out = {}
for phrase, ss, rr in zip(phrases, scores.tolist(), rows.tolist(), strict=True):
    found = {}
    for s, r in zip(ss, rr, strict=True):
        found.setdefault(uuids[r], [uuids[r], labels[r], round(s, 4)])
        if len(found) == 5:
            break
    out[phrase] = list(found.values())
(HERE / f"linked_{key}.json").write_text(json.dumps({"skill": out}))
print(key, len(out), "phrases")
