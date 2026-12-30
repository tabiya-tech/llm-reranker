# Results

Run on 2026-12-30 with 56 labelled job ads from [TechWolf/Skill-XL](https://huggingface.co/datasets/TechWolf/Skill-XL).

**Gemini Decision 2 sorted skills about as well as Gemini 3.5 Flash, at 1/24 of the sorting cost.** Gemini 3.5 Flash-Lite and Jev 1.16 scored lower than both.

## Sorting skills

| Model | Precision | Recall | F1 | Essential skills shared with 3.5 Flash | Sorting cost per 1,000 jobs | Whole-job cost per 1,000 | Sorting time per job (median) | Failed requests |
|---|---|---|---|---|---|---|---|---|
| [Gemini Decision 2](https://ai.google.dev/gemini-api/docs/models/gemini-decision-2) | 50.4% | 47.5% | **48.9** | 50% | $1.17 | $9.41 | 0.5 s | 0% |
| [Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash) | 49.7% | 44.4% | 46.9 | - | $27.95 | $36.19 | 7.8 s | 26% |
| [Jev 1.16](https://docs.typesafe.ai/models) | 37.1% | 52.6% | 43.5 | 44% | $0.28 | $8.51 | 0.3 s | 0% |
| [Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) | 54.8% | 34.1% | 42.0 | 44% | $1.23 | $9.46 | 0.9 s | 26% |
| No sorting: keep every skill | 15.2% | 55.2% | 23.9 | - | - | - | - | - |

- **Precision:** share of kept skills that are in the ad's labels. **Recall:** share of labelled skill groups with at least one kept skill. **F1** combines the two.
- **Whole job** adds the job-attributes step, run once per ad on Gemini 2.5 Flash and shared by every model: $8.24 per 1,000 jobs and 13.7 s per job. The two steps run in parallel, so the median whole job takes 13.7 s with every model.

## Matching text to ESCO

Right entry ranked first / in the top 5:

| Embedding model | Job titles (542) | HOUSE skills (560) | TECH skills (612) |
|---|---|---|---|
| [tabiya/all-MiniLM-L6-v2-occupation-fine-tuned](https://huggingface.co/tabiya/all-MiniLM-L6-v2-occupation-fine-tuned) | 45.4% / 74.4% | 34.6% / 53.8% | 38.9% / 60.6% |
| [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | 35.1% / 64.2% | **42.7% / 72.0%** | **52.6% / 75.5%** |
| [tabiya/all-mpnet-base-v2-occupation-fine-tuned](https://huggingface.co/tabiya/all-mpnet-base-v2-occupation-fine-tuned) | **50.7% / 78.4%** | 32.0% / 52.3% | 41.0% / 61.1% |

The models fine-tuned on occupations are better at job titles, and plain mpnet is better at skills.

## What to keep in mind

- Only 55% of the labelled skill groups reach the candidate lists, so no model could score above 55% recall.
- Both Gemini 3.5 models rejected the request on 20 of the 56 ads, where the skill list was long. Those were retried without the strict output format, and the answers are included in the scores.
- Decision 2's wording was chosen on 10 practice ads. The Gemini 3.5 models used the repo's existing prompt, and Jev reused Decision 2's wording.
- Skill-XL doesn't label skills as essential or optional, so the essential column shows agreement with 3.5 Flash, not correctness.
- The ads are from the United States, January 2024. Each model ran once per ad.
- Costs use list prices. Jev's was an introductory price that doubles on 2027-01-01.

`results.json` has the full figures, including ranges.
