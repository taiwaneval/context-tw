# Context-TW 1.1 Public Self-Evaluation Kit

[![PyPI](https://img.shields.io/pypi/v/context-tw)](https://pypi.org/project/context-tw/)
[![Python versions](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/context-tw/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/taiwaneval/context-tw/blob/main/LICENSE)

Evaluate how well a model's answers reflect Taiwan's local context. The
standalone Python runner lets you preview the evaluation, run a three-judge
panel and rescore saved answers.

For automatic dataset downloads or a single command that also runs LaborCalc-TW
and AdminCalc-TW, use [TaiwanEval CLI](https://github.com/taiwaneval/taiwaneval-cli).
Context-TW still requires a judge panel for scoring.

## Quick Start

### 1. Install the runner from PyPI

Use Python 3.11 or newer in a fresh virtual environment.

```sh
python -m pip install 'context-tw==1.1.0'
context-tw-eval --help
```

### 2. Get the matching public files

The Python package contains the runner. Download and extract the
[v1.1.0 source ZIP](https://github.com/taiwaneval/context-tw/archive/refs/tags/v1.1.0.zip)
and open the extracted directory in your terminal, or use Git instead.

```sh
git clone --depth 1 --branch v1.1.0 https://github.com/taiwaneval/context-tw.git
cd context-tw
```

Run the remaining commands from this directory. It contains the public
questions in `data/`, reference scores in `baseline/` and judge configuration
templates in `examples/`. The `v1.0` in the dataset filename identifies the
question set used by the Context-TW 1.1 scoring protocol.

### 3. Preview the evaluation offline

The plan command reads the public dataset locally. It makes no model calls
and requires no API keys.

```sh
context-tw-eval plan \
  --dataset data/slots-v1.0-public-100.json \
  --model your-model-id \
  --target-vendor other \
  --base-url https://your-openai-compatible-endpoint/v1
```

### 4. Configure the judges and run

```sh
cp examples/judges.example.json judges.json
```

Edit the judge endpoints and environment variable names in `judges.json`.
Set the credentials in your environment, including `TARGET_API_KEY` for the
target. Keep credentials, local configuration and run outputs out of Git.

Replace the model ID, base URL and vendor below. Use `other` only for an
unlisted vendor. Verify that hidden geolocation is disabled before passing
`--geo-off-verified`. This step sends prompts to the target and answers to
the judges. Check data permissions and [costs](#call-counts--reference-cost)
before running.

```bash
context-tw-eval run \
  --dataset data/slots-v1.0-public-100.json \
  --model your-model-id \
  --target-vendor other \
  --base-url https://your-openai-compatible-endpoint/v1 \
  --api-key-env TARGET_API_KEY \
  --geo-off-verified \
  --panel-config judges.json \
  --baseline baseline/public-100-scores-v1.1.json \
  --output-dir ./out/my-model
```

The default `direct` mode allows 2,048 output tokens. For reasoning models, use `--answer-mode max` (8,192 tokens, also the default for `cot`). Use `--max-tokens` to override the budget. Start a fresh output directory when changing settings. For offline `score`, pass the original mode and budget (including `--max-tokens 1024` for older default direct runs).

Outputs written to `--output-dir`:
- `raw_predictions.jsonl` (target responses, separate from judging)
- `verdicts.jsonl` (per-judge structured verdicts and exhausted errors)
- `items_scored.jsonl` (complete 3-vote outcomes and explicit `incomplete` items)
- `result.json` (v1 contract: `score`, `ci_95`, `denominator`, `incomplete_count`, `judge_panel_status`, `baseline_ref`, agreement kappa, paired diffs)
- `report.md` (readable summary with caveats)

## Public evaluation scope

The [public dataset](https://github.com/taiwaneval/context-tw/tree/v1.1.0/data)
covers 100 slots and 285 items (85 L0, 100 L1 and 100 L2). The official
panel uses [Rubric v1.3.0](https://github.com/taiwaneval/context-tw/blob/v1.1.0/RUBRIC_v1.3.0.md)
and judge prompt `sys2_v3_option_a`. The public files exclude private
holdout slots and raw baseline responses.

## Endpoint Protocols (No OpenRouter Lock-In)

1. **Target model:** any standard OpenAI-compatible `/chat/completions` endpoint (`base_url`, `api_key_env`, `model`).
2. **Reasoning judges (`claude-haiku-5-5`, `mistralai/mistral-5-flash`):** any configurable OpenAI-compatible `/chat/completions` endpoint. Provider-specific extras (e.g., privacy routing or usage flags) are strictly opt-in via `extra_body`.
3. **Decision judges (`gemini-decision-2`, reserve `gpt-6-luna-decision`):** a configurable System-One Decisions endpoint accepting `state` + 5 structured `questions` (standard `/chat/completions` endpoints do not implement this protocol).
4. **Optional single-key example:** `examples/judges.openrouter.example.json` shows an optional convenience layout using OpenRouter. Parity of that single-key route against the original multi-endpoint study has **not** been live-verified.
5. **Custom judges (`mode: "custom_judges"`):** you may substitute three OpenAI-compatible judges, but outputs are tagged `custom_judges` and cannot be compared directly against Context-TW 1.1 public scores (changing judges shifted public L1 means by an average of 18.1 points between 1.0 and 1.1).

## Vendor Substitution (`--target-vendor`)

If the evaluated model's base vendor shares a vendor with a primary judge (`gemini-decision-2`, `claude-haiku-5-5`, `mistralai/mistral-5-flash`), that judge is replaced with `gpt-6-luna-decision`. When `model` cannot be classified automatically, the CLI refuses to proceed until you pass `--target-vendor` (a known vendor or `other`).

## Completeness Guard (`< 3` Votes)

Any item with failed target generation or fewer than 3 valid judge verdicts after retries is marked `incomplete`, excluded from complete panel scores, and listed in `incomplete_count` and `incomplete_items`.

## Call Counts & Reference Cost

- Target generation: `285` calls (`L0=85`, `L1=100`, `L2=100`).
- Three-judge panel: `855` calls (`285 × 3`).
- Reference judge list cost: **~US$0.50 per model** (derived from the published study's US$0.41 for 235 items). Target generation cost is separate.

## Uncertainty, Judge Error & Public-vs-Holdout Note

- **95% CI:** domain-stratified percentile bootstrap over slots (`10,000` resamples, seed `701`). Covers **question sampling only**, not judge error.
- **Judge error reference (separate from CI):** 235 labelled items gave weighted panel accuracy `0.944` vs best single judge `0.915` (95% CI of diff: `[-0.3, +9.0]` pts). Two human audits gave opposite signals: `+1.7` pts on the 30-item agreement sample (used during panel selection) versus `-53.3` pts on the 30-item blind disagreement sample (4 of 5 stricter flips checked had real errors). A non-independent 24-item spot check of newly wrong items found 10 real errors, 8 strictness calls, and 6 judge errors. Judge repeatability has not been measured.
- **Public-100 baseline only:** `baseline/public-100-scores-v1.1.json` contains item-level scores (`behavior_class`, `score`, `assumed_region`, `refusal_or_filter`) for the 12 released models across the 100 public slots (3,420 items), with **no raw model answers**. Totals of 4,020 items reported in the methodology study also include the 50 private holdout slots (600 items).

## Development

To work on the runner locally, run `python -m pip install -e .` from a
source checkout in a separate virtual environment.
