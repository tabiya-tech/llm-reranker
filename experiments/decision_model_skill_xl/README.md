# Can a decision model sort job skills as well as an LLM?

For each job ad, llm-reranker takes a list of candidate skills and sorts them into essential, optional or discarded. An LLM does this today. We tested whether a decision model, which only answers multiple-choice questions, can do it instead, and then whether it can also do the other LLM step, job attributes. Results are in [RESULTS.md](RESULTS.md).

This branch has two parts: the switch in the app (`RERANKER_SKILL_RANKER=llm|decision`, see the main README) and, in this folder, the scripts for the test. It is an experiment, not a release.

## How the test works

1. Rebuild 111 labelled job ads from [TechWolf/Skill-XL](https://huggingface.co/datasets/TechWolf/Skill-XL) (CC BY 4.0, [paper](https://arxiv.org/abs/2505.24640)).
2. Find candidate skills in each ad with Tabiya's entity model and linker.
3. Try wordings for the decision model on 10 practice ads, then freeze one.
4. Sort the skills of the 56 test ads with each model, using the same lists.
5. Separately, compare embedding models at matching job titles and skill phrases to ESCO.
6. Link the skills again with the best model for skills (all-mpnet-base-v2) and repeat step 4 on the new lists.
7. Turn job attributes into multiple-choice questions, with no generated summary, and compare the answers with today's LLM.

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

Then job attributes, and the sorting again on the mpnet lists:

```bash
python whole_job.py practice && python tune_attributes.py                      # the chosen settings are in frozen_attributes.json
python whole_job.py test decision,jev,llm && python whole_job.py test llmA,llmB
python report_attributes.py                     # writes results_attributes.json
python relink.py minilm_tuned && python relink.py mpnet && python relink.py mpnet_tuned
python lists.py report                          # writes results_lists.json; the cut-offs are in frozen_floors.json
python resort.py check                          # free: confirms the inputs
python resort.py decision,jev 0.5 4 && python resort.py flash 2.9 8 && python resort.py flash25 1.2 8 && python resort.py lite 0.8 8
python report_resort.py                         # writes results_resort.json
```

`run.py`, `jev.mjs`, `whole_job.py` and `resort.py` make paid calls. Our runs cost about $6.60 on Vertex AI and $0.06 on TypeSafe. `run.py` stops before $10, `whole_job.py` before $1.85 (set `CAP` to change it) and `resort.py` before the limit given as its second argument. Job ads, model answers and embeddings are not in the repo.
