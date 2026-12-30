# Results

Run on 2026-12-30 and 31 with 56 labelled job ads from [TechWolf/Skill-XL](https://huggingface.co/datasets/TechWolf/Skill-XL).

- **Sorting skills:** Gemini Decision 2 had the highest F1, slightly ahead of Gemini 3.5 Flash at about 1/28 of the sorting cost.
- **Linking matters more than the choice of model:** finding the candidate skills with all-mpnet-base-v2 instead of the fine-tuned MiniLM raised every model's F1 by 9 to 12 points.
- **Job attributes:** a decision model can do this step too, far cheaper and faster, but Decision 2 gives the same answer as today's LLM on only 68% of attributes. Jev 1.16 does on 77%.

## Sorting skills

| Model | F1 with MiniLM lists | F1 with mpnet lists | Precision | Recall | Sorting cost per 1,000 jobs | Sorting time per job (median) | Ads rejected |
|---|---|---|---|---|---|---|---|
| [Gemini Decision 2](https://ai.google.dev/gemini-api/docs/models/gemini-decision-2) | 48.9 | **58.1** | 56.2% | 60.2% | $1.08 | 0.5 s | 0 |
| [Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash) | 46.9 | 56.9 | 55.4% | 58.5% | $30.67 | 7.7 s | 18 |
| [Gemini 2.5 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash), the default today | 42.0 (20 ads) | 53.7 | 47.0% | 62.6% | $11.29 | 15.0 s | 18 |
| [Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) | 42.0 | 52.9 | 59.2% | 47.8% | $1.31 | 1.1 s | 18 |
| [Jev 1.16](https://docs.typesafe.ai/models) | 43.5 | 52.6 | 43.6% | 66.3% | $0.25 | 0.35 s | 0 |
| No sorting: keep every skill | 23.9 | 35.5 | 23.8% | 69.6% | - | - | - |

- **Precision:** share of kept skills that are in the ad's labels. **Recall:** share of labelled skill groups with at least one kept skill. **F1** combines the two. Every column after the first F1 is for the mpnet lists.
- Gemini 2.5 Flash sorted only 20 ads with the MiniLM lists. On those same 20 ads it scored 53.5 with mpnet.

## Whole job: sorting and job attributes

| | Cost per 1,000 jobs | Time per job (median) |
|---|---|---|
| Gemini Decision 2 for both steps | $1.56 | 0.53 s |
| Jev 1.16 for both steps | $0.36 | 0.38 s |
| Gemini 2.5 Flash for both steps | $19.70 | 16.9 s |

The decision models were timed on whole jobs. The 2.5 Flash row combines separate runs of its two steps, taking the slower one for each ad.

## Job attributes: same answer as today's LLM

There are no labels for these fields, so this shows agreement with Gemini 2.5 Flash, **not** correctness.

| | Earnings | Physical demand | Social interaction | Career growth | All attributes | Work activities (F1) |
|---|---|---|---|---|---|---|
| Gemini 2.5 Flash, run twice | 64% | 98% | 98% | 86% | **87%** | **84** |
| Jev 1.16 | 60% | 87% | 83% | 80% | **77%** | **68** |
| Gemini Decision 2 | 55% | 85% | 74% | 59% | **68%** | **69** |
| Always the most common answer | 47% | 54% | 72% | 74% | **62%** | **55** |

The decision models return no summary, confidence or reasoning; those fields stay empty.

## Choosing the linker

What reaches the candidate lists, on the 56 ads:

| Embedding model | Labelled skill groups in the lists | Precision if every skill is kept | Median list length |
|---|---|---|---|
| [tabiya/all-MiniLM-L6-v2-occupation-fine-tuned](https://huggingface.co/tabiya/all-MiniLM-L6-v2-occupation-fine-tuned) | 55.2% | 15.2% | 102.5 |
| [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | **69.6%** | **23.8%** | 92.5 |
| [tabiya/all-mpnet-base-v2-occupation-fine-tuned](https://huggingface.co/tabiya/all-mpnet-base-v2-occupation-fine-tuned) | 61.6% | 17.4% | 106.5 |

Right ESCO entry ranked first / in the top 5, on separate test sets:

| Embedding model | Job titles (542) | HOUSE skills (560) | TECH skills (612) |
|---|---|---|---|
| all-MiniLM-L6-v2-occupation-fine-tuned | 45.4% / 74.4% | 34.6% / 53.8% | 38.9% / 60.6% |
| all-mpnet-base-v2 | 35.1% / 64.2% | **42.7% / 72.0%** | **52.6% / 75.5%** |
| all-mpnet-base-v2-occupation-fine-tuned | **50.7% / 78.4%** | 32.0% / 52.3% | 41.0% / 61.1% |

The models fine-tuned on occupations are better at job titles, and plain mpnet is better at skills. Job titles stayed linked with the fine-tuned MiniLM in every run here.

## What to keep in mind

- Even with mpnet, 30% of the labelled skill groups never reach the lists, so no model could score above 70% recall.
- All three Gemini Flash models rejected the request on the same 18 ads (20 for the two 3.5 models with the MiniLM lists), where the skill list was long. Those were retried without the strict output format, and the answers are included in the scores.
- Decision 2's sorting wording and both models' attribute wording were chosen on 10 practice ads. The Gemini Flash models used the repo's existing prompts, and Jev reused Decision 2's sorting wording.
- Both decision models return the maximum of 10 work activities for most ads, so the number of activities says little.
- Skill-XL doesn't label skills as essential or optional, so F1 only shows whether the right skills were kept.
- The ads are from the United States, January 2024, while the earnings levels are Kenyan shilling amounts judged for Zambia. Each model sorted each list once.
- `POST /rank/skills` and the optional occupation-skills step still use an LLM.
- Costs use list prices. Jev's was an introductory price that doubles on 2027-01-01.

The full figures, including ranges, are in `results.json` (MiniLM lists), `results_resort.json` (mpnet lists), `results_lists.json` and `results_attributes.json`.
