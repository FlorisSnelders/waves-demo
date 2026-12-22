# Waves Network: call transcript → candidate note → top 3 vacancies

A small, explainable pipeline for Waves' recruiters. It takes the transcript of a recorded candidate call and produces:

1. a **structured candidate note** (Dutch): summary, key fields, red flags, missing info and follow-up actions, ready for the CRM
2. the **top 3 matching vacancies**, each with a 0–100 score, the warnings that caused penalties, a one-line reason per factor and a one-sentence verdict
3. a **team suggestion** ("Team Infra", "Team Energie", …) based on the candidate's field

All data is fictional: 20 vacancies with invented employers (including deliberate near-duplicates), 15 development transcripts and 10 hold-out test transcripts, all messy Dutch calls with ground truth.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your OPENAI_API_KEY in .env
python precompute.py          # runs all 25 transcripts once and caches the results (~35 s, ~$0.03)
python eval.py                # dev set vs test set against the ground truth, writes results/eval.json
streamlit run app.py
```

**Snelle modus (vooraf verwerkt)**, under *Instellingen* in the sidebar and on by default, shows the precomputed result instantly, so the demo needs no network. A transcript without a precomputed result (e.g. a pasted one) is processed live, step by step (~10–12 s). With the toggle off, every call is processed live. The result screen looks the same in both modes.

Look and feel: `.streamlit/config.toml` sets a light theme with Waves blue (`#1E6FD9`) and hides Streamlit's developer chrome. If you drop `waves.svg` (or `waves.png`) into this folder, it appears at the top of the sidebar; `python brand.py` then copies the logo's blue into the theme.

## Architecture (5 lines)

1. `extract.py`: transcript → `CandidateProfile` (pydantic) using one LLM call in JSON mode at temperature 0. On a validation error it retries once with the error. A deterministic pass guarantees that anything missing is in `ontbrekende_info`, and that nothing extracted is listed there.
2. `match.py`: six **soft filters** (field, level, certificates, experience, distance, driving licence) each give a 0–1 score and a Dutch warning, and never exclude a vacancy. **Embeddings** add a semantic score. The candidate's level (junior / medior / senior) is derived in code, not by the LLM.
3. `score = 100 × (0.4 × semantic + 0.6 × weighted filter fit)`, with all weights in `config.py`. A second LLM call explains the top 3 per factor; it gets the computed numbers and cannot change them.
4. `llm.py` is the only file that talks to a model: the OpenAI client with an optional `base_url`, plus a disk cache. **Azure OpenAI (EU), an OpenAI EU project or a local Ollama model is a config change in `.env`, not a code change.**
5. `app.py` (Streamlit, Dutch UI) shows the note and the match cards, and exports a "CRM-ready JSON". `precompute.py` and `eval.py` make the demo reproducible and measurable.

### How a score is built (no black box)

| Factor | Share of total | How it is scored |
|---|---|---|
| Inhoudelijke match (embeddings) | 40% | cosine(profile text, vacancy text), min-max rescaled over the vacancy set. Damped only when the absolute fit is weak (cosine < 0.68), so the best of a bad set does not show as 100. Label sterk / redelijk / zwak. |
| Vakgebied | 18% | same field 1.0, related field 0.5 (e.g. uitvoering ↔ werkvoorbereiding), other or unknown 0 |
| Certificaten | 12% | 1.0 if all required certificates are present (VOL-VCA covers VCA basis, HVK covers MVK). Each missing one multiplies the score by how hard it is to get: VCA basis 0.7 ("binnen 1 dag te halen"), MVK 0.3. |
| Afstand | 12% | haversine × 1.3 as an estimate of road km. Full score within the candidate's max (a stated travel time counts as ~1 km per minute; default 50 km), then down to 0 at max + 50%. |
| Niveau | 6% | candidate level from years and title: < 3 years junior, 3–8 medior, > 8 senior; "leerling" caps at junior, "assistent" at medior. Same level 1.0, one apart 0.5, two apart 0.1, with "⚠ Overgekwalificeerd" / "⚠ Ondergekwalificeerd". |
| Ervaring | 6% | years ÷ minimum, capped at 1. Related-field years count half; years in an unrelated field count 0. |
| Rijbewijs | 6% | B < C < CE. B where C is needed scores 0.3; not discussed scores 0.6 with a warning. |

Within the 60% filter part the weights are vakgebied 30, certificaten 20, afstand 20, niveau 10, ervaring 10, rijbewijs 10. A top score below **60** is shown as "geen sterke match" (no strong match), with the advice to keep the candidate in the pool.

## Test protocol

**Prompts frozen at `91dc981`** (commit `91dc981f78031800421a9685e16d7a8cf613075a`).
Prompts, weights, thresholds and the 20 vacancies were fixed in that commit. The 10 hold-out transcripts
in `data/transcripts_test/` were written after it, and nothing was tuned on their results.

The order is visible in git: freeze `91dc981` → README hash `438906c` → test transcripts and ground truth `b340cd5` (committed before the first run) → results `05cf833`.

## Evaluation (`gpt-4o-mini` + `text-embedding-3-small`)

| Metric | Ontwikkelset (15) | Testset (10) |
|---|---:|---:|
| Woonplaats / rijbewijs / vakgebied | 100% / 100% / 100% | 100% / 100% / 100% |
| Certificates, precision / recall | 100% / 100% | 100% / 100% |
| Salary discussed / max distance / notice period | 100% / 100% / 100% | 100% / 100% / 100% |
| Years of experience (± 1) / level | 100% / 100% | 90% / 90% |
| **Top-1 / top-3 hit rate** (no-match counts as correct below 60) | 100% / 100% | **80% / 90%** |
| Avg. latency per call (live, the matching step adds ~0.3 s for one embedding call) | 9.7 s | 11.2 s |
| Avg. estimated cost per call | $0.00107 | $0.00101 |

> De testset is geschreven na het bevriezen van de prompts; dat zijn de eerlijke cijfers.

`python eval.py` regenerates these numbers. The development set is what I tuned on, so its 100% is an upper bound. The test set is harder on purpose (transcription errors, a mind change, a 10-turn call, a rambling call, a candidate between two roles, a swapped speaker label, vague answers, a no-match case and near-duplicate vacancies). It fails on:

- **Test 09 · Esther (no-match).** A logistics worker who applied for the excavator job scores 76 on it. Her field is correctly "unknown" (0 points), but every other filter is satisfied (VCA, licence B, 0 km, level), and her *wish* pulls the semantic score up. The embedding compares what someone wants, not what they have done.
- **Test 10 · Joost (near-duplicate).** A 6-year uitvoerder gets Assistent Uitvoerder 97 vs Uitvoerder 96. Six years is "medior", equidistant from the junior assistant role and the senior uitvoerder role, and the job title can only cap the level down, never raise it.
- **Test 07 · Kim (vague).** "Paar jaar" became 2 years despite the no-invention rule. The match itself is still right.

Several correct calls are tight (Sander V13 100 vs V01 99; Rob V06 99 vs V11 98): near-duplicate vacancies are decided by small differences. This is a small, self-written smoke test, not a benchmark. The next step is a few dozen real, anonymised calls labelled by recruiters.

### Edge cases in the data (useful for the demo)

| Transcript | What it shows |
|---|---|
| `10_tim` | Near-miss: perfect fit but no VCA. Penalised, not excluded, with "⚠ Mist VCA basis (binnen 1 dag te halen)". |
| `06_henk-jan` | Over-qualified: Uitvoerder 99 vs. Assistent Uitvoerder 87 with "⚠ Overgekwalificeerd: 14 jaar ervaring voor assistent-functie". Also an unrealistic salary wish (red flag). |
| `13_pieter`, `14_anouk` | No good match: top score 40 / 33, so "geen sterke match". |
| `03_bram` | Role requires driving licence C; he has B. Still top 1, with a warning and a red flag. |
| `09_femke` | Lives in Groningen, far from the obvious match in Amsterdam (her max is 60 km). Still the best option, flagged. |
| `05_kevin` | Wants assistant level: Assistent Uitvoerder 100 vs. Uitvoerder (same town) 86. |
| `11_ricardo` | Fits two fields (installatietechniek and energie). |
| `12_jordy` | Job-hopper: five employers in three years. Red flag. |
| `07_lotte`, `15_marco` | Calls cut short: missing fields show up under "ontbrekende info" instead of being invented. |
| `Test 01`–`Test 10` | The hold-out set; selectable in the app as "Test 01 · Sander" etc. |

## Privacy

- **Fake data only.** All names, employers and calls are fictional. No real candidates or Waves employees appear.
- In production, call transcripts are personal data. Process them only with **EU data residency and zero data retention**: an OpenAI EU project, or Azure OpenAI in an EU region. Alternatively, run a **local model** (e.g. via Ollama on a GPU server) behind the same `llm.py` wrapper, so no transcript leaves Waves' environment.
- Send the model only what it needs. Store notes in the CRM, not in a separate database. Keep the disk cache off (or encrypted, with short retention) in production.
- The model proposes; the recruiter decides. Scores are advisory and every penalty is visible, which also matters for the EU AI Act (recruitment is a high-risk use case).

## Production path

- Wrap the pipeline in a small **FastAPI** service: `POST /calls/{id}/process` takes the transcript (or receives it via the transcription tool's webhook), returns the note plus matches, and **writes both into the CRM through its API**: the note on the candidate, the matches as suggestions. Recruiters keep working in the CRM, with no new app to learn.
- Vacancies come from the CRM. Their embeddings are refreshed when a vacancy changes.
- Log recruiter feedback (accepted or rejected suggestion, edited note fields) to measure quality over time and to tune the weights.

## Next steps

1. **Real evaluation set:** 50–100 anonymised calls with recruiter-labelled fields and best matches, plus a regression test that runs on every prompt change.
2. **Fix what the test set found:** cap the score when the field does not fit; embed only proven experience, not wishes; let the job title raise the level as well as cap it; check numbers against the transcript in code.
3. **Show ties as ties:** when #1 and #2 are within ~3 points, present both as equivalent options.
4. **Learn the weights** from recruiter decisions (for example a logistic regression on the factor scores) instead of hand-setting them.
5. **Extra factors:** salary fit (wish vs. range, currently only a red flag), contract preferences, the candidate's stated preference ("geen stap terug").
6. **Real travel times** via a routing service (e.g. self-hosted OSRM), including public transport for candidates without a car.
7. **Strict structured outputs** (JSON schema) instead of JSON mode with a retry.
8. **PII redaction** (e.g. BSN, phone numbers) before any external model call, plus a DPIA.

## Decisions taken while building

- `vakgebied` uses the key `infra` for "infra / ondergrondse infra". The other six fields keep their names.
- The ground truth may list two fields, or two best vacancies, for a candidate who fits both; either counts as correct.
- "Salary discussed" counts as detected when a salary wish was extracted.
- Each check is backed up in code, not just in the prompt: certificate names are normalised (VCA → "VCA basis"), placeholders such as "onbekend" become `null`, and contradictory `ontbrekende_info` entries are dropped.
- The HTTP client asks for gzip instead of brotli, because the `brotli` and `httpx2` versions on the demo laptop disagree on brotli's API.
- `precompute.py` holds the shared pipeline function, because the app's demo mode needs it.
- No `waves.svg` was available, so the theme uses `#1E6FD9`; `brand.py` switches to the logo's blue once the file is added.
- Fast mode falls back to live processing when no precomputed result exists, so a pasted transcript works with the toggle on.
- Ground truth for the new fields: a stated travel time counts as ~1 km per minute (the rule the prompt already used); vague amounts ("paar jaar") are `null`; `niveau` is the code rule applied to the true years and title; "geen" means no notice period.
- Tuned on the development set before the freeze: distance score drops to 0 at max + 50% and weighs 20 (level 10), and semantic damping only applies to weak fits. Both fixed a wrong top-1 for Marco (Grondwerker Rotterdam vs. a machinist job 81 km away).
- The certificate metric counts only the 10 canonical certificates that matching uses (decided before the test run), so a forklift licence is not scored on its spelling.
