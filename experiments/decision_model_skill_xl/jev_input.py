"""Writes jev_practice.json / jev_test.json: exactly the text and questions Decision 2 got, in the frozen wording."""

import json

import common as C
import wordings

from app.job_context import build_job_description_context
from app.job_ranking.prompts.repository import PromptRepository
from utils.classifier_linked_entities import full_details_from_context, skills_to_prompt_dicts

w = json.loads((C.HERE / "frozen.json").read_text())["decision_wording"]
s = C.settings()
b = wordings.builder(w, PromptRepository().load(s))
D = C.docs()
for split, ids in (("practice", C.PRACTICE), ("test", C.TEST)):
    out = []
    for i in ids:
        c = C.candidates(D[i], s)
        q = b.questions(skills_to_prompt_dicts(c, description_by_esco=None))
        out.append(
            {
                "i": i,
                "split": split,
                "wording": w,
                "context": b.context(
                    full_details_from_context(build_job_description_context(D[i], settings=s))
                ),
                "uuids": [x.esco_uuid for x in c],
                "questions": [x.model_dump() for x in q],
            }
        )
    (C.HERE / f"jev_{split}.json").write_text(json.dumps(out))
    print(
        split,
        len(out),
        "ads",
        sum(len(o["questions"]) for o in out),
        "questions, ~tokens",
        sum(len(json.dumps(o)) for o in out) // 4,
    )
