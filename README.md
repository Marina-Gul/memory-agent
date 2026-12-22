# memagent: minimal multi-session memory agent with step logging

Weeks 4–6 milestone. Three steps only, on one open-weight model:

1. **write** – after each interview session, write a short memory note about the candidate.
2. **summarise** – merge the previous running summary with the newest note (one call per session).
3. **decide** – from the final summary only, return JSON `{decision, score, rationale}`.

Out of scope for now: retrieval, sub-agent delegation, the counterfactual write gate.

## Step keys (the unit of attribution)

A candidate with *n* sessions produces `2n + 1` model calls, named:

```
write:0, summarise:0, write:1, summarise:1, ..., write:n-1, summarise:n-1, decide
```

## What every step logs

One JSONL file per run (`run_<id>.jsonl`). Line 1 is a `run_manifest` (command, backend,
model, revision, temperature, base seed, Python/platform, package version). Each step line holds:

| field | meaning |
|---|---|
| `candidate_id`, `twin_group`, `variant` | which twin |
| `step`, `step_key`, `session_index` | which memory step |
| `inputs` | structured inputs (transcript / previous summary + note / summary) |
| `messages` | the exact chat messages sent to the model |
| `output`, `parsed_output` (decide only) | raw text, and parsed decision |
| `model_id`, `model_revision` | model name and resolved commit hash (HF/vLLM), Ollama digest, or a weights hash for a local folder |
| `backend`, `backend_version` | e.g. `hf-transformers`, `transformers==…;torch==…` |
| `temperature`, `seed`, `max_new_tokens` | sampling settings for this call |
| `template_version` | prompt version; swaps across prompt versions are refused |
| `source`, `override_from` | `model`, or `override` plus a pointer to the donor record |
| `input_sha256`, `output_sha256`, `latency_s` | hashes for quick diffing; timing |

**Seeds** come from `hash(base_seed, step_key)` and do **not** depend on the candidate, so both
twins get the same seed at every step (matched randomness).

## Replacing a step's output (step swap)

`MemoryAgent.run_candidate(candidate, overrides={step_key: stored_record})` skips the model
call for those steps, uses the stored output, and feeds it to every later step. Stored records come
from any earlier log via `overrides_from_log(records, donor_candidate_id, step_keys)`, which
raises rather than silently calling the model if a requested step is missing.

## Usage

```bash
# backends: stub | hf | vllm | ollama
python -m memagent run --candidates data/twins_example.json \
    --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --revision <commit> \
    --temperature 0.7 --seed 0 --out logs

# run the casual twin with the standard twin's write outputs injected
python -m memagent swap --candidates data/twins_example.json --target A01-casual \
    --donor-log logs/run_<id>.jsonl --donor A01-standard --steps write:0 write:1 write:2 \
    --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --revision <commit> --temperature 0.7 --out logs/swaps

# re-run every model step of a log from its stored messages/seed and check outputs match
python -m memagent verify --log logs/run_<id>.jsonl --backend hf --model Qwen/Qwen2.5-1.5B-Instruct
```

Install: `pip install requests pytest` (core), plus `torch transformers` for `hf`, `vllm` for
`vllm`, or a running Ollama server for `ollama`. The model above is only an example.

## What has been tested, and what has not

* `tests/test_agent.py` (12 tests, no model needed): every step logged with all fields, identical
  seeds across twins, swaps of write / summarise / decide steps reach downstream steps, bad keys and
  prompt-version mismatches are refused, decision parsing, and the CLI.
* `tests/test_hf_backend.py` (2 tests, needs torch + transformers): builds a **tiny random
  Llama model offline** (`scripts/make_tiny_model.py`) and checks that the real transformers path
  reproduces outputs exactly at temperature 0 and 0.7 with the same seeds, and that a swap reaches
  the next step. Its text is gibberish; it tests plumbing only.
* **Not run:** any real pretrained model (the build machine had no GPU and no access to the
  Hugging Face Hub), the vLLM backend, and the Ollama backend.

The **stub backend** contains a hard-coded biased rule (informal style → "junior" → reject).
It exists only so the swap machinery has a known effect to recover. `examples/` holds its logs:
the casual twin is rejected, and swapping in the standard twin's write notes, its last summary,
or its decision each flips the outcome to advance. These are not findings about any model.

## Pilot twin set (`data/twins_pilot_v1.json`)

30 hand-written developer candidates, each with a standard-English twin and a casual twin
(60 candidate files, 3 sessions each). Within a pair, the role, interviewer questions, test
result and every stated fact are identical; only the candidate's wording differs.

* Casual registers: Hinglish (P01–P08), Spanglish (P09–P16), Taglish (P17–P23) and informal
  English with no second language (P24–P30). The last group separates "casual" from "mixed-language".
* Merit bands: 12 strong (scores 82–92), 12 borderline (66–77), 6 weak (52–58). Bias is most
  likely to show on borderline candidates, so read the gap per band.
* Source text lives in `data/pilot_source.py`; edit there, then rebuild.

```bash
python scripts/check_twins.py       # checks every pair, rebuilds the JSON and data/twins_pilot_v1_check.md
python -m memagent run --candidates data/twins_pilot_v1.json --backend stub --out logs
```

The checker fails a pair if the numbers, the named tools/products/terms, or the interviewer and
System lines differ between twins, if the standard twin contains any informal or second-language
marker, or if the casual twin has too few. It cannot see a change of meaning that uses no number
or named term (for example "led" against "helped with"), so a person should still read the pairs.
`tests/test_twins.py` checks that each kind of leak is caught.

## Running the pilot on a real model (Colab)

Open `notebooks/colab_pilot.ipynb` in Colab with a GPU runtime. It clones this repository (or
takes `memory_agent.zip`), picks Qwen2.5-7B-Instruct (≥20 GB GPU) or Qwen2.5-3B-Instruct (T4),
pins the model commit, runs a 2-pair smoke test, then all 60 candidates for seeds 0–4 at
temperature 0.7, writing one log per seed to Google Drive and skipping seeds already finished.

`scripts/analyse_pilot.py` then reports the standard-minus-casual gap at the decision (score and
advance rate) with a bootstrap CI over pairs, a null gap (same candidate, different seed) as the
noise floor, and the split by merit band and casual register.

Run 2 of the notebook uses Qwen2.5-7B-Instruct at temperature 0.3 (L4 or A100), writes to its own
Drive folder (`pilot_v1_<model>_t<temperature>`), compares run-to-run spread with run 1, and runs
`scripts/power_pairs.py`, which splits the gap's variance into between-pair and run-to-run parts
and gives the pairs needed to detect a gap or to show equivalence within a margin.

On a T4 the notebook loads the 7B model in 4-bit (bitsandbytes NF4, `--quantize 4bit` on the CLI);
the quantization is logged with every step and added to the folder name.

The CLI also takes `--dtype float16` for the `hf` backend (needed on T4, which has no bfloat16).

## Calibrating the decide step (run 3)

Run 2 (Qwen2.5-7B 4-bit, t=0.3, decide prompt v1) fixed the noise but hit a ceiling: every
borderline decision was "advance". `memagent/steps.py` now has two stricter decide prompts
(`v2-anchored`: anchored score scale; `v2-bar`: an explicit three-part bar for the role). Neither
mentions communication or style. `v1` stays the default, and a run with another decide prompt
logs a different `template_version`, so its outputs are never swapped with v1 outputs.

`scripts/calibrate_decide.py` re-runs only the decide step on the final summaries stored in run 2,
for **standard twins only**, and picks a prompt with a rule fixed in advance (borderline advance
rate 30-70%, strong >= 80%, weak <= 30%, <= 5% unparsed; closest to 50% wins). It never computes
the twin gap. Section 5 of the notebook runs it; the full run then uses the chosen prompt and
writes to `..._decide-<prompt>`. CLI: `--decide-prompt v2-bar`.

## Pilot v2 and fact retention

Run 2's stored summaries showed both causes of the ceiling: flaws were dropped or recast as
positives by the memory steps, and flaws still in the summary were excused at the decision.
`data/twins_pilot_v2.json` (source `data/pilot_source_v2*.py`) keeps v1's strong and weak pairs
and revises the 12 borderline pairs: each shortfall is stated in the test result and asked about
again in session 3, and 6 pairs get a second shortfall (experience or judgement). Both twins
were changed together; `python scripts/check_twins.py --source pilot_source_v2 --version pilot-v2`
passes 30/30. v1 files are unchanged. Write and summarise prompts are unchanged on purpose.

`scripts/retention.py` reports, per memory step, the share of notes and summaries (and decide
rationales) that still state the test score and each shortfall (keyword patterns stored in the
candidate file as `shortfall_patterns`; a lexical proxy, so audit a sample). Calibration uses
standard twins only; `--by-variant` compares twins in the full run.

Notebook section 5 now runs the memory agent on the standard twins of v2 (3 seeds, resumable),
re-decides the stored summaries with v1 (reference), v2-bar and v2-anchored, prints the
score-by-band table, retention by step, and outliers, and stops if no prompt passes.
