# Can a decision model sort job skills as well as an LLM?

For each job ad, llm-reranker takes a list of candidate skills and sorts them into essential, optional or discarded. An LLM does this today. We tested whether a decision model, which only answers multiple-choice questions, can do it instead. Results are in [RESULTS.md](RESULTS.md).

This branch has two parts: the switch in the app (`RERANKER_SKILL_RANKER=llm|decision`, see the main README) and, in this folder, the scripts for the test. It is an experiment, not a release.

## How the test works

1. Rebuild 111 labelled job ads from [TechWolf/Skill-XL](https://huggingface.co/datasets/TechWolf/Skill-XL) (CC BY 4.0, [paper](https://arxiv.org/abs/2505.24640)).
2. Find candidate skills in each ad with Tabiya's entity model and linker.
3. Try wordings for the decision model on 10 practice ads, then freeze one.
4. Sort the skills of the 56 test ads with each model, using the same lists.
5. Separately, compare embedding models at matching job titles and skill phrases to ESCO.

## Setup

- Python 3.11 with this repo's `requirements.txt`, plus `torch`, `transformers`, `sentence-transformers`, `nltk` and `pandas`. Node 22 or newer for Jev (`npm install` in this folder).
- `data/development.csv` and `data/test.csv` from Skill-XL, in this folder.

| Setting | What it is |
|---|---|
| `CLASSIFIER_REPO` | a checkout of Tabiya's livelihoods classifier (entity model code, linker, ESCO files, linking test sets) |
| `GOOGLE_APPLICATION_CREDENTIALS` | a Google Cloud service account file with Vertex AI access |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI region, `global` by default |
| `TYPESAFE_API_KEY` | TypeSafe key, for Jev only |

## Run

```bash
python prep.py linker && python prep.py ads && python prep.py classify 0 1
python fit.py                                   # how many labelled skills reach our lists
python run.py practice decision:branch,decision:evidence,decision:evidence_strict,decision:sentence,lite,flash,attrs
python practice.py                              # compare wordings; the chosen one is in frozen.json
python run.py test decision:evidence_strict,lite,flash,attrs
python jev_input.py && node jev.mjs jev_practice.json 0.2 && node jev.mjs jev_test.json 1
python link.py embed minilm_tuned && python link.py embed mpnet && python link.py embed mpnet_tuned && python link.py score
python report.py                                # writes results.json
```

`run.py` and `jev.mjs` make paid calls (about $2.60 and $0.02 for our run). `run.py` stops before $10. Job ads, model answers and embeddings are not in the repo.
