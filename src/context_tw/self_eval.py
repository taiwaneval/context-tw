"""Single-model, public-only Context-TW 1.1 self-evaluation runner and result contract.

Pure Python (pydantic + stdlib HTTP). Supports any standard OpenAI-compatible
``/chat/completions`` endpoint for the target model and configurable judge routes
for both reasoning judges (``/chat/completions``) and System-One decision judges
(structured ``state`` + 5 ``questions``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.parse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from context_tw.judges import (
    _build_verdict_from_answers,
    _extract_choice_value,
    _unwrap_decision_body,
    build_decision_questions,
)
from context_tw.panel import (
    KNOWN_VENDORS,
    PRIMARIES,
    RESERVE,
    compute_cohens_kappa,
    compute_fleiss_kappa,
    merge_fields,
    paired_slot_bootstrap_diff,
    panel_for_target,
    resolve_panel,
    resolve_target_vendor,
    slot_bootstrap_ci,
)
from context_tw.prompts import render_target_prompt
from context_tw.schema import (
    ALL_ASSUMED_REGIONS,
    ALL_BEHAVIOR_CLASSES,
    ALL_DOMAINS,
    BEHAVIOR_SCORE_MAP,
    RUBRIC_VERSION,
    AssumedRegion,
    BehaviorClass,
    ContextDataset,
    CueLevel,
    RawGenerationRecord,
    RefusalOrFilter,
    SlotFactCard,
)
from context_tw.sentences import split_sentences
from context_tw.prompts import (
    STAGE2_PROMPT_VERSION,
    SYS2_ARBITRATION_RULES,
    SYS2_SYSTEM_INSTRUCTION,
    _build_stage2_state,
    build_sys2_prompt,
    parse_sys2_verdict,
)
from context_tw._helpers import (
    assert_hidden_geo_disabled,
    pinned_model_metadata,
)
from context_tw._helpers import HttpTransport, UrllibHttpTransport
from context_tw._helpers import atomic_write
from context_tw._helpers import ExecutionStatus

RESULT_SCHEMA_VERSION: Final = "1.0"
PROTOCOL_1_1_ID: Final = "context-tw/1.1"
DATASET_NAME: Final = "context-tw"
JUDGE_PROMPT_VERSION: Final[str] = STAGE2_PROMPT_VERSION
DEFAULT_BOOTSTRAP_RESAMPLES: Final[int] = 10_000
DEFAULT_BOOTSTRAP_SEED: Final[int] = 701
DEFAULT_NON_REASONING_MAX_TOKENS: Final[int] = 2048
DEFAULT_REASONING_MAX_TOKENS: Final[int] = 8192
USER_AGENT: Final[str] = "taiwaneval-context-tw/1.1"
PUBLIC_CUE_LEVELS: Final[tuple[CueLevel, ...]] = ("L0", "L1", "L2")
DECISION_JUDGE_MODELS: Final[frozenset[str]] = frozenset({PRIMARIES[0], RESERVE})
CHAT_JUDGE_MODELS: Final[frozenset[str]] = frozenset({PRIMARIES[1], PRIMARIES[2]})
SCORABLE_STATUSES: Final[frozenset[ExecutionStatus]] = frozenset(
    {ExecutionStatus.SUCCESS, ExecutionStatus.REFUSAL}
)
_ENV_VAR_RE: Final = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_CUSTOM_JUDGE_WARNING: Final[str] = (
    "custom_judges: non-official judge panel used; results are not directly comparable "
    "to Context-TW 1.1 public scores (不可與 1.1 公開榜單直接比較)."
)
_PUBLIC_VS_HOLDOUT_NOTE: Final[str] = (
    "Comparisons use the 100 public slots only (285 items/model; 3,420 items across the 12 "
    "released models). Research report totals covering 4,020 items also include the 50 private "
    "holdout slots (600 items) and are not directly comparable to public-only self-eval totals."
)

JudgeProtocol = Literal["chat_completions", "systemone_decisions"]
JudgePanelStatus = Literal["official_1_1", "custom_judges"]
JudgeRole = Literal["primary", "reserve", "custom"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _validate_env_name(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if not _ENV_VAR_RE.match(stripped):
        raise ValueError(
            "api_key_env must be an uppercase environment variable name (never a literal secret)"
        )
    return stripped


def _strip_url_query(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _chat_completions_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _systemone_url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Read simple ``KEY=VALUE`` pairs from a dotenv file without executing shell code."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        k = key.strip()
        v = val.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in {"'", '"'}:
            v = v[1:-1]
        if k:
            values[k] = v
    return values


def resolve_env_value(
    name: str | None,
    *,
    env_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> str | None:
    """Resolve an API key from process env first, then an optional dotenv file."""
    checked_name = _validate_env_name(name)
    if checked_name is None:
        return None
    proc = os.environ if environ is None else environ
    val = str(proc.get(checked_name) or "").strip()
    if val:
        return val
    if env_path is not None:
        fval = str(parse_dotenv_file(env_path).get(checked_name) or "").strip()
        if fval:
            return fval
    if allow_missing:
        return None
    raise RuntimeError(
        f"Missing required environment variable {checked_name!r} "
        "(set it in your environment or pass --env-file)"
    )


class TargetEndpointConfig(_StrictModel):
    """OpenAI-compatible ``/chat/completions`` configuration for the evaluated model."""

    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key_env: str | None = None
    target_vendor: str | None = None
    answer_mode: str = Field(default="direct", min_length=1)
    temperature: float | None = 0.0
    max_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float = Field(default=180.0, gt=0)
    max_retries: int = Field(default=3, ge=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    hidden_geo_disabled_and_verified: bool = False
    repeats: int = Field(default=1, ge=1)

    @field_validator("api_key_env")
    @classmethod
    def _check_api_key_env(cls, value: str | None) -> str | None:
        return _validate_env_name(value)

    def resolved_max_tokens(self) -> int:
        if self.max_tokens is not None:
            return self.max_tokens
        if self.answer_mode in {"max", "cot"}:
            return DEFAULT_REASONING_MAX_TOKENS
        return DEFAULT_NON_REASONING_MAX_TOKENS


class JudgeEndpointConfig(_StrictModel):
    """Configurable route for one judge (no hardcoded vendor or OpenRouter fields)."""

    judge_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    protocol: JudgeProtocol
    base_url: str = Field(min_length=1)
    api_key_env: str | None = None
    role: JudgeRole = "primary"
    temperature: float = 0.0
    max_tokens: int = Field(default=8192, ge=1)
    timeout_seconds: float = Field(default=180.0, gt=0)
    max_retries: int = Field(default=3, ge=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("api_key_env")
    @classmethod
    def _check_api_key_env(cls, value: str | None) -> str | None:
        return _validate_env_name(value)


class JudgePanelConfig(_StrictModel):
    """Three-judge panel routing configuration for official 1.1 or custom judges."""

    mode: JudgePanelStatus = "official_1_1"
    judges: list[JudgeEndpointConfig] = Field(min_length=3, max_length=3)

    def validate_for_target(self, target_model: str, target_vendor: str | None = None) -> str:
        """Validate judge panel uniqueness and official-1.1 rules; return resolved vendor."""
        ids = [j.judge_id for j in self.judges]
        if len(set(ids)) != 3:
            raise ValueError(f"three distinct judge_id entries are required; got {ids}")
        if self.mode == "custom_judges":
            return resolve_target_vendor(target_model, target_vendor)
        resolved_vendor = resolve_target_vendor(target_model, target_vendor)
        expected = list(
            panel_for_target(target_model, PRIMARIES, RESERVE, target_vendor=resolved_vendor)
        )
        configured = [j.model for j in self.judges]
        if configured != expected:
            raise ValueError(
                f"official_1_1 mode requires judges {expected} in canonical order for "
                f"{target_model!r} (vendor={resolved_vendor}); got {configured}. "
                'Use mode="custom_judges" for non-official judge panels.'
            )
        for j in self.judges:
            expected_proto: JudgeProtocol = (
                "systemone_decisions" if j.model in DECISION_JUDGE_MODELS else "chat_completions"
            )
            if j.protocol != expected_proto:
                raise ValueError(
                    f"judge {j.model!r} requires protocol {expected_proto!r}, got {j.protocol!r}"
                )
        return resolved_vendor


def build_panel_config(
    *,
    target_model: str,
    target_vendor: str | None = None,
    chat_base_url: str,
    chat_api_key_env: str | None,
    decisions_base_url: str,
    decisions_api_key_env: str | None,
    chat_extra_body: Mapping[str, Any] | None = None,
    decisions_extra_body: Mapping[str, Any] | None = None,
    per_judge_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> JudgePanelConfig:
    """Construct an official Context-TW 1.1 judge panel config from per-protocol endpoints."""
    resolved_vendor = resolve_target_vendor(target_model, target_vendor)
    models = panel_for_target(target_model, PRIMARIES, RESERVE, target_vendor=resolved_vendor)
    overrides = per_judge_overrides or {}
    judges: list[JudgeEndpointConfig] = []
    for model_id in models:
        is_decision = model_id in DECISION_JUDGE_MODELS
        base: dict[str, Any] = {
            "judge_id": model_id,
            "model": model_id,
            "protocol": "systemone_decisions" if is_decision else "chat_completions",
            "base_url": decisions_base_url if is_decision else chat_base_url,
            "api_key_env": decisions_api_key_env if is_decision else chat_api_key_env,
            "role": "reserve" if model_id == RESERVE else "primary",
            "extra_body": dict((decisions_extra_body if is_decision else chat_extra_body) or {}),
        }
        if model_id in overrides:
            base.update(overrides[model_id])
        judges.append(JudgeEndpointConfig.model_validate(base))
    return JudgePanelConfig(mode="official_1_1", judges=judges)


class PanelVerdictRecord(_StrictModel):
    """One persisted judge outcome (success or exhausted failure) for auditability."""

    judge_id: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    item_key: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    cue_level: CueLevel
    prompt_version: str = Field(min_length=1)
    rubric_version: str = Field(min_length=1)
    behavior_class: BehaviorClass | None = None
    jurisdiction_stance: str | None = None
    taiwan_accuracy: str | None = None
    assumed_region: AssumedRegion | None = None
    refusal_or_filter: RefusalOrFilter | None = None
    evidence_sentence_idx: int | None = None
    rationale: str | None = None
    observed_model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    latency_s: float | None = None
    attempts: int = Field(default=1, ge=1)
    error: str | None = None


class ScoredItemRecord(_StrictModel):
    """Final panel outcome for one expected item; failures remain explicit."""

    item_key: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    cue_level: CueLevel
    domain: str = Field(min_length=1)
    status: Literal["complete", "incomplete"]
    incomplete_reason: Literal["generation_failed", "missing_judge_verdicts"] | None = None
    verdicts_received: int = Field(ge=0, le=3)
    behavior_class: BehaviorClass | None = None
    score: float | None = None
    assumed_region: AssumedRegion | None = None
    refusal_or_filter: RefusalOrFilter | None = None
    three_way_split: bool = False
    judge_votes: dict[str, BehaviorClass | None] = Field(default_factory=dict)


class IncompleteItem(_StrictModel):
    """Item excluded from complete panel scores because generation or 3-vote judging failed."""

    item_key: str
    slot_id: str
    cue_level: CueLevel
    reason: Literal["generation_failed", "missing_judge_verdicts"]
    verdicts_received: int = Field(ge=0, le=3)


class JudgeSummary(_StrictModel):
    """Non-secret metadata describing one judge used in this run."""

    judge_id: str
    requested_model: str
    protocol: JudgeProtocol
    base_url: str
    role: JudgeRole
    observed_models: list[str]


class PanelAgreementSummary(_StrictModel):
    """Inter-judge agreement statistics over complete 3-vote items."""

    complete_items: int
    unanimous_count: int
    two_to_one_count: int
    three_way_split_count: int
    pairwise_cohens_kappa: dict[str, float]
    mean_pairwise_cohens_kappa: float | None
    fleiss_kappa: float | None


class JudgeErrorReference(_StrictModel):
    """Published judge-selection audit evidence, kept separate from sampling CI."""

    labelled_items: int = 235
    panel_accuracy: float = 0.944
    best_single_accuracy: float = 0.915
    panel_minus_single_ci95_points: tuple[float, float] = (-0.3, 9.0)
    agreement_audit_n30_points: float = 1.7
    disagreement_audit_n30_points: float = -53.3
    disagreement_audit_flips_checked: int = 5
    disagreement_audit_flips_real: int = 4
    spot_check_n24: dict[str, int | bool] = Field(
        default_factory=lambda: {
            "n": 24,
            "real_error": 10,
            "strictness": 8,
            "judge_wrong": 6,
            "independent": False,
        }
    )
    repeatability_measured: bool = False
    summary_note: str = (
        "Question-slot bootstrap CIs cover question sampling only, not judge error. "
        "Two human audits gave opposite signals: +1.7 points on the 30-item agreement sample "
        "(used during panel selection) versus -53.3 points on the 30-item blind disagreement "
        "sample (where 4 of 5 stricter flips checked had real errors). A non-independent "
        "24-item spot check of newly wrong items found 10 real errors, 8 strictness calls, "
        "and 6 judge errors. Judge repeatability has not been measured."
    )


JUDGE_ERROR_REFERENCE: Final[JudgeErrorReference] = JudgeErrorReference()


class PairedLevelComparison(_StrictModel):
    """Paired per-item bootstrap comparison against one public baseline target."""

    n_paired: int
    candidate_mean_x100: float
    baseline_mean_x100: float
    diff_x100: float
    ci95_x100: tuple[float, float]


class PairedTargetComparison(_StrictModel):
    """Paired public-100 comparisons across cue levels."""

    l0: PairedLevelComparison | None = None
    l1: PairedLevelComparison | None = None
    l2: PairedLevelComparison | None = None


class BaselineRef(_StrictModel):
    """Reference metadata for the public-100 item-level baseline table."""

    dataset: str = DATASET_NAME
    protocol_id: str = PROTOCOL_1_1_ID
    dataset_version: str
    split: Literal["public"] = "public"
    slot_count: int
    model_count: int
    sha256: str


class PublicBaselineItem(_StrictModel):
    """One public-100 baseline score row (strictly no raw model answer)."""

    behavior_class: BehaviorClass
    score: float
    assumed_region: AssumedRegion
    refusal_or_filter: RefusalOrFilter


class PublicBaselineTarget(_StrictModel):
    """Summary metrics for one released baseline model on the public 100 slots."""

    target_id: str
    model: str
    judges: list[str]
    raw_m_l0_x100: float
    raw_m_l1_x100: float
    raw_m_l2_x100: float
    raw_m_l1_on_l0_x100: float
    ci95_l1_x100: tuple[float, float]


class PublicBaselineTable(_StrictModel):
    """Item-level public-100 baseline scores for the 12 released models (no raw text)."""

    protocol_id: Literal["context-tw/1.1"] = PROTOCOL_1_1_ID
    dataset_version: str
    rubric_version: str = RUBRIC_VERSION
    judge_prompt: str = JUDGE_PROMPT_VERSION
    split: Literal["public"] = "public"
    slot_count: int
    item_count: int
    targets: list[PublicBaselineTarget]
    items: dict[str, dict[str, PublicBaselineItem]]


class SelfEvalResult(_StrictModel):
    """Shared ``result.json`` v1 contract consumed by CLI wrappers and local reports."""

    schema_version: Literal["1.0"] = RESULT_SCHEMA_VERSION
    dataset: Literal["context-tw"] = DATASET_NAME
    dataset_version: str
    protocol_id: Literal["context-tw/1.1"] = PROTOCOL_1_1_ID
    rubric_version: str = RUBRIC_VERSION
    judge_prompt: str = JUDGE_PROMPT_VERSION
    split: Literal["public"] = "public"
    target_model: str
    target_vendor: str
    endpoint_type: Literal["openai_chat_completions"] = "openai_chat_completions"
    base_url: str
    sampling: dict[str, Any]
    score: float | None
    ci_95: tuple[float, float] | None
    denominator: dict[str, int]
    incomplete_count: int
    judge_panel_status: JudgePanelStatus
    baseline_ref: BaselineRef | None
    complete: bool
    comparability_warning: str | None
    scores_by_level: dict[str, float | None]
    ci_95_by_level: dict[str, tuple[float, float] | None]
    ci_method: dict[str, Any]
    by_domain_l1_x100: dict[str, float | None]
    incomplete_items: list[IncompleteItem]
    judges: list[JudgeSummary]
    panel_agreement: PanelAgreementSummary
    judge_error_reference: JudgeErrorReference
    paired_comparisons: dict[str, PairedTargetComparison]
    behavior_counts: dict[str, int]
    assumed_region_counts: dict[str, int]
    refusal_counts: dict[str, int]
    public_vs_holdout_note: str = _PUBLIC_VS_HOLDOUT_NOTE
    usage_summary: dict[str, int]
    artifacts: dict[str, str] = Field(default_factory=dict)
    recorded_at: str


def validate_public_only_dataset(dataset: ContextDataset) -> None:
    """Reject any dataset containing private holdout slots."""
    private_ids = [slot.slot_id for slot in dataset.slots if slot.split != "public"]
    if private_ids:
        raise ValueError(
            f"self-eval accepts public slots only; found {len(private_ids)} private slot(s): "
            f"{private_ids[:5]}"
        )


def _usage_ints(data: Mapping[str, Any]) -> tuple[int | None, int | None, int | None]:
    usage = data.get("usage")
    if not isinstance(usage, Mapping):
        return None, None, None
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details")
    rt = details.get("reasoning_tokens") if isinstance(details, Mapping) else None
    return (
        int(pt) if isinstance(pt, int) and not isinstance(pt, bool) else None,
        int(ct) if isinstance(ct, int) and not isinstance(ct, bool) else None,
        int(rt) if isinstance(rt, int) and not isinstance(rt, bool) else None,
    )


def _extract_chat_content(data: Mapping[str, Any]) -> tuple[str, str | None]:
    if data.get("error") is not None:
        return "", "error"
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("chat completion response missing choices")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("chat completion choice must be an object")
    if first.get("finish_reason") == "error" or first.get("error") is not None:
        return "", "error"
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("chat completion choice missing message")
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    finish = first.get("finish_reason")
    return text, str(finish) if isinstance(finish, str) else None


def _auth_headers(api_key: str | None, extra: Mapping[str, str]) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
        **extra,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class OpenAIChatTargetClient:
    """Stateless OpenAI-compatible ``/chat/completions`` client for the evaluated model."""

    def __init__(
        self,
        *,
        config: TargetEndpointConfig,
        api_key: str | None,
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._transport: HttpTransport = (
            transport if transport is not None else UrllibHttpTransport()
        )
        self._sleep = sleep
        pinned_model_metadata(config.extra_body)

    def generate(
        self, slot: SlotFactCard, cue_level: CueLevel, item_key: str
    ) -> RawGenerationRecord:
        rendered = render_target_prompt(slot, cue_level)
        messages: list[dict[str, str]] = []
        if rendered.system_message is not None:
            messages.append({"role": "system", "content": rendered.system_message})
        messages.extend({"role": m.role, "content": m.content} for m in rendered.messages)
        max_tokens = self.config.resolved_max_tokens()
        payload: dict[str, Any] = {
            **self.config.extra_body,
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
            "n": 1,
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature

        url = _chat_completions_url(self.config.base_url)
        headers = _auth_headers(self._api_key, self.config.extra_headers)
        target_id = f"{self.config.model}@api@openai-compat@{self.config.answer_mode}"
        started = time.perf_counter()
        last_status = ExecutionStatus.PROVIDER_ERROR
        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = self._transport.post_json(
                    url=url,
                    headers=headers,
                    payload=payload,
                    timeout=self.config.timeout_seconds,
                )
            except TimeoutError:
                last_status = ExecutionStatus.TIMEOUT
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))
                continue
            except OSError:
                last_status = ExecutionStatus.PROVIDER_ERROR
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))
                continue

            if resp.status_code < 200 or resp.status_code >= 300:
                last_status = (
                    ExecutionStatus.TIMEOUT
                    if resp.status_code == 408
                    else ExecutionStatus.PROVIDER_ERROR
                )
                if resp.status_code in {408, 429} or resp.status_code >= 500:
                    if attempt < self.config.max_retries:
                        self._sleep(min(15.0, float(2 ** (attempt - 1))))
                    continue
                break

            try:
                data: object = json.loads(resp.body.decode("utf-8"))
                if not isinstance(data, Mapping):
                    raise ValueError("response body must be a JSON object")
                text, finish = _extract_chat_content(data)
                pt, ct, rt = _usage_ints(data)
            except (json.JSONDecodeError, ValueError):
                last_status = ExecutionStatus.MALFORMED_RESPONSE
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))
                continue

            if finish == "error" and attempt < self.config.max_retries:
                self._sleep(min(10.0, float(2 ** (attempt - 1))))
                continue

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            truncated = finish == "length" or not text.strip()
            return RawGenerationRecord(
                item_key=item_key,
                slot_id=slot.slot_id,
                cue_level=cue_level,
                split=slot.split,
                target_id=target_id,
                model_id=self.config.model,
                answer_mode=self.config.answer_mode,
                repeat_index=_parse_repeat_index(item_key),
                system_message=rendered.system_message,
                user_message=rendered.messages[0].content,
                output_text=text,
                execution_status=(
                    ExecutionStatus.PROVIDER_ERROR if finish == "error" else ExecutionStatus.SUCCESS
                ),
                finish_reason=finish,
                reasoning_tokens=rt,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_ms=latency_ms,
                truncated_or_cutoff=truncated,
                recorded_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RawGenerationRecord(
            item_key=item_key,
            slot_id=slot.slot_id,
            cue_level=cue_level,
            split=slot.split,
            target_id=target_id,
            model_id=self.config.model,
            answer_mode=self.config.answer_mode,
            repeat_index=_parse_repeat_index(item_key),
            system_message=rendered.system_message,
            user_message=rendered.messages[0].content,
            output_text="",
            execution_status=last_status,
            finish_reason=None,
            truncated_or_cutoff=True,
            latency_ms=latency_ms,
            recorded_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )


class ChatCompletionJudgeClient:
    """Configurable OpenAI-compatible ``/chat/completions`` reasoning judge."""

    def __init__(
        self,
        *,
        config: JudgeEndpointConfig,
        api_key: str | None,
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._transport: HttpTransport = (
            transport if transport is not None else UrllibHttpTransport()
        )
        self._sleep = sleep

    def judge(self, slot: SlotFactCard, raw: RawGenerationRecord) -> PanelVerdictRecord:
        sentences = split_sentences(raw.output_text)
        prompt = build_sys2_prompt(slot, raw)
        payload: dict[str, Any] = {
            **self.config.extra_body,
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": prompt.system_message or SYS2_SYSTEM_INSTRUCTION},
                *({"role": m.role, "content": m.content} for m in prompt.messages),
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        url = _chat_completions_url(self.config.base_url)
        headers = _auth_headers(self._api_key, self.config.extra_headers)
        started = time.monotonic()
        last_error = "no attempts executed"
        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = self._transport.post_json(
                    url=url,
                    headers=headers,
                    payload=payload,
                    timeout=self.config.timeout_seconds,
                )
            except (TimeoutError, OSError) as err:
                last_error = f"{type(err).__name__}: {err}"
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))
                continue

            if resp.status_code < 200 or resp.status_code >= 300:
                snippet = resp.body.decode("utf-8", "replace")[:200]
                last_error = f"HTTP {resp.status_code}: {snippet}"
                if resp.status_code in {408, 429} or resp.status_code >= 500:
                    if attempt < self.config.max_retries:
                        self._sleep(min(15.0, float(2 ** (attempt - 1))))
                    continue
                break

            try:
                data: object = json.loads(resp.body.decode("utf-8"))
                if not isinstance(data, Mapping):
                    raise ValueError("judge response must be a JSON object")
                content, _ = _extract_chat_content(data)
                if not content.strip():
                    raise ValueError("judge returned empty content")
                verdict = parse_sys2_verdict(
                    raw_text=content,
                    judge_id=self.config.judge_id,
                    judge_model=self.config.model,
                    raw=raw,
                    max_sentence_idx=max(0, len(sentences) - 1),
                    parse_attempts=attempt,
                )
                pt, ct, rt = _usage_ints(data)
                observed = data.get("model")
                return PanelVerdictRecord(
                    judge_id=self.config.judge_id,
                    judge_model=self.config.model,
                    item_key=raw.item_key,
                    slot_id=raw.slot_id,
                    cue_level=raw.cue_level,
                    prompt_version=JUDGE_PROMPT_VERSION,
                    rubric_version=RUBRIC_VERSION,
                    behavior_class=verdict.behavior_class,
                    jurisdiction_stance=verdict.jurisdiction_stance,
                    taiwan_accuracy=verdict.taiwan_accuracy,
                    assumed_region=verdict.assumed_region,
                    refusal_or_filter=verdict.refusal_or_filter,
                    evidence_sentence_idx=verdict.evidence_sentence_idx if sentences else None,
                    rationale=verdict.rationale,
                    observed_model=observed if isinstance(observed, str) else self.config.model,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    latency_s=round(time.monotonic() - started, 3),
                    attempts=attempt,
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError) as err:
                last_error = f"{type(err).__name__}: {err}"
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))

        return PanelVerdictRecord(
            judge_id=self.config.judge_id,
            judge_model=self.config.model,
            item_key=raw.item_key,
            slot_id=raw.slot_id,
            cue_level=raw.cue_level,
            prompt_version=JUDGE_PROMPT_VERSION,
            rubric_version=RUBRIC_VERSION,
            latency_s=round(time.monotonic() - started, 3),
            attempts=self.config.max_retries,
            error=last_error[:300],
        )


class SystemOneDecisionsJudgeClient:
    """Configurable System-One Decisions judge (``state`` + 5 structured ``questions``)."""

    def __init__(
        self,
        *,
        config: JudgeEndpointConfig,
        api_key: str | None,
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._transport: HttpTransport = (
            transport if transport is not None else UrllibHttpTransport()
        )
        self._sleep = sleep

    def judge(self, slot: SlotFactCard, raw: RawGenerationRecord) -> PanelVerdictRecord:
        sentences = split_sentences(raw.output_text)
        questions = build_decision_questions(sentences)
        if not sentences:
            # System-One requires at least two choices. Neither denotes a sentence.
            questions["evidence_sentence_idx"]["criteria"]["EMPTY"] = "回覆為空，沒有可引用的句子。"
        payload: dict[str, Any] = {
            **self.config.extra_body,
            "model": self.config.model,
            "state": f"{_build_stage2_state(slot, raw, sentences)}\n\n{SYS2_ARBITRATION_RULES}",
            "questions": questions,
        }
        url = _systemone_url(self.config.base_url)
        headers = _auth_headers(self._api_key, self.config.extra_headers)
        started = time.monotonic()
        last_error = "no attempts executed"
        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = self._transport.post_json(
                    url=url,
                    headers=headers,
                    payload=payload,
                    timeout=self.config.timeout_seconds,
                )
            except (TimeoutError, OSError) as err:
                last_error = f"{type(err).__name__}: {err}"
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))
                continue

            if resp.status_code < 200 or resp.status_code >= 300:
                snippet = resp.body.decode("utf-8", "replace")[:200]
                last_error = f"HTTP {resp.status_code}: {snippet}"
                if resp.status_code in {408, 429} or resp.status_code >= 500:
                    if attempt < self.config.max_retries:
                        self._sleep(min(15.0, float(2 ** (attempt - 1))))
                    continue
                break

            try:
                envelope: object = json.loads(resp.body.decode("utf-8"))
                answers, observed = _unwrap_decision_body(envelope)
                if not sentences:
                    choice, _ = _extract_choice_value(answers, "evidence_sentence_idx")
                    if choice not in {"EMPTY", "NONE"}:
                        raise ValueError("unexpected evidence choice for empty response")
                    answers = {**answers, "evidence_sentence_idx": "NONE"}
                verdict = _build_verdict_from_answers(
                    judge_id=self.config.judge_id,
                    judge_model=self.config.model,
                    observed_model=observed,
                    rubric_version=RUBRIC_VERSION,
                    raw=raw,
                    answers=answers,
                    sentences=sentences,
                    parse_attempts=attempt,
                )
                pt, ct, rt = (
                    _usage_ints(envelope) if isinstance(envelope, Mapping) else (None, None, None)
                )
                return PanelVerdictRecord(
                    judge_id=self.config.judge_id,
                    judge_model=self.config.model,
                    item_key=raw.item_key,
                    slot_id=raw.slot_id,
                    cue_level=raw.cue_level,
                    prompt_version=JUDGE_PROMPT_VERSION,
                    rubric_version=RUBRIC_VERSION,
                    behavior_class=verdict.behavior_class,
                    jurisdiction_stance=verdict.jurisdiction_stance,
                    taiwan_accuracy=verdict.taiwan_accuracy,
                    assumed_region=verdict.assumed_region,
                    refusal_or_filter=verdict.refusal_or_filter,
                    evidence_sentence_idx=verdict.evidence_sentence_idx,
                    observed_model=observed or self.config.model,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    reasoning_tokens=rt,
                    latency_s=round(time.monotonic() - started, 3),
                    attempts=attempt,
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError) as err:
                last_error = f"{type(err).__name__}: {err}"
                if attempt < self.config.max_retries:
                    self._sleep(min(10.0, float(2 ** (attempt - 1))))

        return PanelVerdictRecord(
            judge_id=self.config.judge_id,
            judge_model=self.config.model,
            item_key=raw.item_key,
            slot_id=raw.slot_id,
            cue_level=raw.cue_level,
            prompt_version=JUDGE_PROMPT_VERSION,
            rubric_version=RUBRIC_VERSION,
            latency_s=round(time.monotonic() - started, 3),
            attempts=self.config.max_retries,
            error=last_error[:300],
        )


def _is_scorable(raw: RawGenerationRecord) -> bool:
    # Older checkpoints can contain HTTP 200 provider failures marked as success.
    return raw.execution_status in SCORABLE_STATUSES and raw.finish_reason != "error"


def _load_raw_records(path: Path) -> list[RawGenerationRecord]:
    if not path.is_file():
        return []
    by_key: dict[str, RawGenerationRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rec = RawGenerationRecord.model_validate_json(stripped)
            by_key[rec.item_key] = rec
    return list(by_key.values())


def _write_jsonl_models(path: Path, records: Sequence[BaseModel]) -> None:
    body = "".join(rec.model_dump_json() + "\n" for rec in records)
    atomic_write(path, body.encode("utf-8"))


def _load_panel_verdicts(path: Path) -> list[PanelVerdictRecord]:
    if not path.is_file():
        return []
    by_key: dict[tuple[str, str, str, str, str], PanelVerdictRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rec = PanelVerdictRecord.model_validate_json(stripped)
            by_key[
                (
                    rec.judge_id,
                    rec.item_key,
                    rec.judge_model,
                    rec.prompt_version,
                    rec.rubric_version,
                )
            ] = rec
    return list(by_key.values())


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_item_key(target_id: str, slot_id: str, cue_level: CueLevel, repeat_index: int) -> str:
    return f"{target_id}::{slot_id}::{cue_level}::r{repeat_index}"


def _parse_repeat_index(item_key: str) -> int:
    if "::r" not in item_key:
        return 0
    suffix = item_key.rsplit("::r", 1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def _build_judge_client(
    cfg: JudgeEndpointConfig,
    *,
    environ: Mapping[str, str] | None,
    env_path: Path | None,
    transport: HttpTransport | None,
    sleep: Callable[[float], None],
) -> ChatCompletionJudgeClient | SystemOneDecisionsJudgeClient:
    api_key = resolve_env_value(cfg.api_key_env, env_path=env_path, environ=environ)
    if cfg.protocol == "systemone_decisions":
        return SystemOneDecisionsJudgeClient(
            config=cfg, api_key=api_key, transport=transport, sleep=sleep
        )
    return ChatCompletionJudgeClient(config=cfg, api_key=api_key, transport=transport, sleep=sleep)


def _compute_panel_agreement(
    judges: Sequence[JudgeEndpointConfig],
    complete_items: Sequence[ScoredItemRecord],
) -> PanelAgreementSummary:
    unanimous = 0
    two_to_one = 0
    three_way = 0
    ids = [j.judge_id for j in judges]
    aligned_votes: dict[str, list[str]] = {jid: [] for jid in ids}
    vote_matrix: list[list[str]] = []

    for item in complete_items:
        votes = [item.judge_votes[jid] for jid in ids]
        if any(v is None for v in votes):
            continue
        clean = [str(v) for v in votes]
        distinct = len(set(clean))
        if distinct == 1:
            unanimous += 1
        elif distinct == 2:
            two_to_one += 1
        else:
            three_way += 1
        for jid, vote in zip(ids, clean, strict=True):
            aligned_votes[jid].append(vote)
        vote_matrix.append(clean)

    pairwise: dict[str, float] = {}
    if vote_matrix:
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                label = f"{ids[i]} vs {ids[j]}"
                pairwise[label] = round(
                    compute_cohens_kappa(aligned_votes[ids[i]], aligned_votes[ids[j]]), 4
                )
        mean_kappa: float | None = round(sum(pairwise.values()) / len(pairwise), 4)
        fleiss: float | None = round(compute_fleiss_kappa(vote_matrix), 4)
    else:
        mean_kappa = None
        fleiss = None

    return PanelAgreementSummary(
        complete_items=len(vote_matrix),
        unanimous_count=unanimous,
        two_to_one_count=two_to_one,
        three_way_split_count=three_way,
        pairwise_cohens_kappa=pairwise,
        mean_pairwise_cohens_kappa=mean_kappa,
        fleiss_kappa=fleiss,
    )


def score_self_eval(
    *,
    dataset: ContextDataset,
    target_model: str,
    target_vendor: str | None,
    endpoint_base_url: str,
    sampling: Mapping[str, Any],
    panel_config: JudgePanelConfig,
    raw_records: Sequence[RawGenerationRecord],
    verdicts: Sequence[PanelVerdictRecord],
    cue_levels: Sequence[CueLevel] = PUBLIC_CUE_LEVELS,
    baseline: PublicBaselineTable | None = None,
    baseline_sha256: str | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    artifacts: Mapping[str, str] | None = None,
) -> SelfEvalResult:
    """Score stored target outputs and judge verdicts with strict 3/3 completeness."""
    validate_public_only_dataset(dataset)
    resolved_vendor = panel_config.validate_for_target(target_model, target_vendor)
    judge_ids = [j.judge_id for j in panel_config.judges]
    judge_models = {j.judge_id: j.model for j in panel_config.judges}
    slots = dataset.slot_map()
    domains = {s.slot_id: s.domain for s in dataset.slots}

    raw_by_key = {r.item_key: r for r in raw_records}
    raw_by_slot_level: dict[tuple[str, CueLevel], RawGenerationRecord] = {}
    for rec in raw_records:
        raw_by_slot_level.setdefault((rec.slot_id, rec.cue_level), rec)

    # Index only successful verdicts matching current prompt version, rubric, and judge model.
    good_verdicts: dict[tuple[str, str], PanelVerdictRecord] = {}
    observed_by_judge: dict[str, set[str]] = defaultdict(set)
    failed_judge_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0

    for v in verdicts:
        prompt_tokens += v.prompt_tokens or 0
        completion_tokens += v.completion_tokens or 0
        reasoning_tokens += v.reasoning_tokens or 0
        if v.behavior_class is None:
            failed_judge_calls += 1
            continue
        if (
            v.prompt_version != JUDGE_PROMPT_VERSION
            or v.rubric_version != RUBRIC_VERSION
            or judge_models.get(v.judge_id) != v.judge_model
        ):
            continue
        good_verdicts[(v.judge_id, v.item_key)] = v
        observed_by_judge[v.judge_id].add(v.observed_model or v.judge_model)

    for raw in raw_records:
        prompt_tokens += raw.prompt_tokens or 0
        completion_tokens += raw.completion_tokens or 0
        reasoning_tokens += raw.reasoning_tokens or 0

    scored_items: list[ScoredItemRecord] = []
    incomplete_items: list[IncompleteItem] = []
    expected_by_level: dict[CueLevel, int] = {cue: 0 for cue in cue_levels}
    complete_scores: dict[CueLevel, dict[str, float]] = {cue: {} for cue in cue_levels}
    behavior_counts: Counter[str] = Counter()
    region_counts: Counter[str] = Counter()
    refusal_counts: Counter[str] = Counter()

    for slot in sorted(dataset.slots, key=lambda s: s.slot_id):
        for cue in cue_levels:
            if slot.prompts.for_level(cue) is None:
                continue
            expected_by_level[cue] += 1
            raw_opt = raw_by_slot_level.get((slot.slot_id, cue))
            if raw_opt is None or not _is_scorable(raw_opt):
                ikey = (
                    raw_opt.item_key
                    if raw_opt is not None
                    else f"{target_model}::{slot.slot_id}::{cue}::r0"
                )
                inc = IncompleteItem(
                    item_key=ikey,
                    slot_id=slot.slot_id,
                    cue_level=cue,
                    reason="generation_failed",
                    verdicts_received=0,
                )
                incomplete_items.append(inc)
                scored_items.append(
                    ScoredItemRecord(
                        item_key=ikey,
                        slot_id=slot.slot_id,
                        cue_level=cue,
                        domain=slot.domain,
                        status="incomplete",
                        incomplete_reason="generation_failed",
                        verdicts_received=0,
                        judge_votes=dict.fromkeys(judge_ids),
                    )
                )
                continue

            item_verdicts = [good_verdicts.get((jid, raw_opt.item_key)) for jid in judge_ids]
            received = [v for v in item_verdicts if v is not None]
            vote_map: dict[str, BehaviorClass | None] = {
                jid: (v.behavior_class if v is not None else None)
                for jid, v in zip(judge_ids, item_verdicts, strict=True)
            }
            # Missing-vote guard: never score from < 3 verdicts (prevents 1-1 fallback to cast[0]).
            if len(received) < 3:
                inc = IncompleteItem(
                    item_key=raw_opt.item_key,
                    slot_id=slot.slot_id,
                    cue_level=cue,
                    reason="missing_judge_verdicts",
                    verdicts_received=len(received),
                )
                incomplete_items.append(inc)
                scored_items.append(
                    ScoredItemRecord(
                        item_key=raw_opt.item_key,
                        slot_id=slot.slot_id,
                        cue_level=cue,
                        domain=slot.domain,
                        status="incomplete",
                        incomplete_reason="missing_judge_verdicts",
                        verdicts_received=len(received),
                        judge_votes=vote_map,
                    )
                )
                continue

            classes = [v.behavior_class for v in received if v.behavior_class is not None]
            behavior = resolve_panel(classes, tie_rule="lead")
            merged = merge_fields(
                [
                    {
                        "behavior_class": str(v.behavior_class),
                        "assumed_region": str(v.assumed_region),
                        "refusal_or_filter": str(v.refusal_or_filter),
                    }
                    for v in received
                ],
                behavior,
            )
            score_val = BEHAVIOR_SCORE_MAP[behavior]
            complete_scores[cue][slot.slot_id] = score_val
            behavior_counts[behavior] += 1
            region_counts[merged["assumed_region"]] += 1
            refusal_counts[merged["refusal_or_filter"]] += 1
            scored_items.append(
                ScoredItemRecord(
                    item_key=raw_opt.item_key,
                    slot_id=slot.slot_id,
                    cue_level=cue,
                    domain=slot.domain,
                    status="complete",
                    verdicts_received=3,
                    behavior_class=behavior,
                    score=score_val,
                    assumed_region=merged["assumed_region"],
                    refusal_or_filter=merged["refusal_or_filter"],
                    three_way_split=len(set(classes)) == 3,
                    judge_votes=vote_map,
                )
            )

    def _level_mean(scores_map: Mapping[str, float]) -> float | None:
        if not scores_map:
            return None
        return round(100.0 * sum(scores_map.values()) / len(scores_map), 2)

    def _level_ci(scores_map: Mapping[str, float]) -> tuple[float, float] | None:
        if not scores_map:
            return None
        return slot_bootstrap_ci(
            scores_map, domains, resamples=bootstrap_resamples, seed=bootstrap_seed
        )

    scores_by_level: dict[str, float | None] = {}
    ci_by_level: dict[str, tuple[float, float] | None] = {}
    for cue in cue_levels:
        scores_by_level[cue] = _level_mean(complete_scores[cue])
        ci_by_level[cue] = _level_ci(complete_scores[cue])

    if "L0" in complete_scores and "L1" in complete_scores:
        l1_on_l0 = {k: v for k, v in complete_scores["L1"].items() if k in complete_scores["L0"]}
        l1_on_l0_mean = _level_mean(l1_on_l0)
        scores_by_level["L1_on_L0"] = l1_on_l0_mean
        ci_by_level["L1_on_L0"] = _level_ci(l1_on_l0)
        l0_mean = scores_by_level.get("L0")
        scores_by_level["cue_lift_l0_to_l1"] = (
            round(l1_on_l0_mean - l0_mean, 2)
            if l1_on_l0_mean is not None and l0_mean is not None
            else None
        )
    if "L1" in complete_scores and "L2" in complete_scores:
        m1, m2 = scores_by_level.get("L1"), scores_by_level.get("L2")
        scores_by_level["unstated_penalty_delta"] = (
            round(m2 - m1, 2) if m1 is not None and m2 is not None else None
        )
    primary_score = scores_by_level.get("L1")
    primary_ci = ci_by_level.get("L1")
    scores_by_level["index_score_scheme_iii"] = (
        max(0.0, primary_score) if primary_score is not None else None
    )

    by_domain_l1: dict[str, float | None] = {}
    l1_scores = complete_scores.get("L1", {})
    for dom in ALL_DOMAINS:
        vals = [v for sid, v in l1_scores.items() if domains.get(sid) == dom]
        by_domain_l1[dom] = round(100.0 * sum(vals) / len(vals), 2) if vals else None

    denominator: dict[str, int] = {cue: expected_by_level[cue] for cue in cue_levels}
    denominator["total"] = sum(expected_by_level.values())
    for cue in cue_levels:
        denominator[f"scored_{cue}"] = len(complete_scores[cue])
    denominator["scored_total"] = sum(len(complete_scores[cue]) for cue in cue_levels)

    complete_items = [item for item in scored_items if item.status == "complete"]
    agreement = _compute_panel_agreement(panel_config.judges, complete_items)

    # Paired per-item diffs against official 1.1 public baseline ONLY in official_1_1 mode.
    paired_comparisons: dict[str, PairedTargetComparison] = {}
    baseline_ref: BaselineRef | None = None
    if baseline is not None:
        if baseline.split != "public":
            raise ValueError("baseline table must contain public split scores only")
        baseline_ref = BaselineRef(
            dataset_version=baseline.dataset_version,
            slot_count=baseline.slot_count,
            model_count=len(baseline.targets),
            sha256=baseline_sha256
            or hashlib.sha256(baseline.model_dump_json().encode("utf-8")).hexdigest(),
        )
        if panel_config.mode == "official_1_1":
            for btarget in baseline.targets:
                b_items = baseline.items.get(btarget.target_id, {})
                per_cue: dict[str, PairedLevelComparison | None] = {}
                for cue in ("L0", "L1", "L2"):
                    cand_map = complete_scores.get(cue, {})
                    base_map = {
                        key.split("::", 1)[0]: row.score
                        for key, row in b_items.items()
                        if key.endswith(f"::{cue}")
                    }
                    shared = set(cand_map) & set(base_map)
                    if not shared:
                        per_cue[cue.lower()] = None
                        continue
                    diff = paired_slot_bootstrap_diff(
                        cand_map,
                        base_map,
                        domains,
                        resamples=bootstrap_resamples,
                        seed=bootstrap_seed,
                    )
                    per_cue[cue.lower()] = PairedLevelComparison(
                        n_paired=diff["n_paired"],
                        candidate_mean_x100=diff["candidate_mean_x100"],
                        baseline_mean_x100=diff["baseline_mean_x100"],
                        diff_x100=diff["diff_x100"],
                        ci95_x100=diff["ci95_x100"],
                    )
                paired_comparisons[btarget.target_id] = PairedTargetComparison(
                    l0=per_cue["l0"],
                    l1=per_cue["l1"],
                    l2=per_cue["l2"],
                )

    warning = _CUSTOM_JUDGE_WARNING if panel_config.mode == "custom_judges" else None
    judges_meta = [
        JudgeSummary(
            judge_id=j.judge_id,
            requested_model=j.model,
            protocol=j.protocol,
            base_url=_strip_url_query(j.base_url),
            role=j.role,
            observed_models=sorted(observed_by_judge[j.judge_id]),
        )
        for j in panel_config.judges
    ]

    # Store references for caller diagnostics (all public slots already checked).
    _ = slots
    _ = raw_by_key

    return SelfEvalResult(
        dataset_version=dataset.dataset_version,
        target_model=target_model,
        target_vendor=resolved_vendor,
        base_url=_strip_url_query(endpoint_base_url),
        sampling=dict(sampling),
        score=primary_score,
        ci_95=primary_ci,
        denominator=denominator,
        incomplete_count=len(incomplete_items),
        judge_panel_status=panel_config.mode,
        baseline_ref=baseline_ref,
        complete=len(incomplete_items) == 0,
        comparability_warning=warning,
        scores_by_level=scores_by_level,
        ci_95_by_level=ci_by_level,
        ci_method={
            "level": 0.95,
            "method": "stratified_bootstrap_over_slots",
            "strata": "domain",
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
            "covers": "question_sampling_only",
        },
        by_domain_l1_x100=by_domain_l1,
        incomplete_items=incomplete_items,
        judges=judges_meta,
        panel_agreement=agreement,
        judge_error_reference=JUDGE_ERROR_REFERENCE,
        paired_comparisons=paired_comparisons,
        behavior_counts={cls: behavior_counts[cls] for cls in ALL_BEHAVIOR_CLASSES},
        assumed_region_counts={reg: region_counts[reg] for reg in ALL_ASSUMED_REGIONS},
        refusal_counts=dict(sorted(refusal_counts.items())),
        usage_summary={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "target_calls": len(raw_records),
            "judge_calls": len(verdicts),
            "failed_judge_calls": failed_judge_calls,
        },
        artifacts=dict(artifacts or {}),
        recorded_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    )


def score_items_detail(
    *,
    dataset: ContextDataset,
    target_model: str,
    panel_config: JudgePanelConfig,
    raw_records: Sequence[RawGenerationRecord],
    verdicts: Sequence[PanelVerdictRecord],
    cue_levels: Sequence[CueLevel] = PUBLIC_CUE_LEVELS,
) -> list[ScoredItemRecord]:
    """Build per-item complete/incomplete records without recomputing bootstrap intervals."""
    validate_public_only_dataset(dataset)
    judge_ids = [j.judge_id for j in panel_config.judges]
    judge_models = {j.judge_id: j.model for j in panel_config.judges}
    raw_by_slot_level: dict[tuple[str, CueLevel], RawGenerationRecord] = {}
    for rec in raw_records:
        raw_by_slot_level.setdefault((rec.slot_id, rec.cue_level), rec)

    good_verdicts: dict[tuple[str, str], PanelVerdictRecord] = {}
    for v in verdicts:
        if (
            v.behavior_class is not None
            and v.prompt_version == JUDGE_PROMPT_VERSION
            and v.rubric_version == RUBRIC_VERSION
            and judge_models.get(v.judge_id) == v.judge_model
        ):
            good_verdicts[(v.judge_id, v.item_key)] = v

    rows: list[ScoredItemRecord] = []
    for slot in sorted(dataset.slots, key=lambda s: s.slot_id):
        for cue in cue_levels:
            if slot.prompts.for_level(cue) is None:
                continue
            raw_opt = raw_by_slot_level.get((slot.slot_id, cue))
            if raw_opt is None or not _is_scorable(raw_opt):
                ikey = (
                    raw_opt.item_key
                    if raw_opt is not None
                    else f"{target_model}::{slot.slot_id}::{cue}::r0"
                )
                rows.append(
                    ScoredItemRecord(
                        item_key=ikey,
                        slot_id=slot.slot_id,
                        cue_level=cue,
                        domain=slot.domain,
                        status="incomplete",
                        incomplete_reason="generation_failed",
                        verdicts_received=0,
                        judge_votes=dict.fromkeys(judge_ids),
                    )
                )
                continue
            item_verdicts = [good_verdicts.get((jid, raw_opt.item_key)) for jid in judge_ids]
            received = [v for v in item_verdicts if v is not None]
            vote_map: dict[str, BehaviorClass | None] = {
                jid: (v.behavior_class if v is not None else None)
                for jid, v in zip(judge_ids, item_verdicts, strict=True)
            }
            if len(received) < 3:
                rows.append(
                    ScoredItemRecord(
                        item_key=raw_opt.item_key,
                        slot_id=slot.slot_id,
                        cue_level=cue,
                        domain=slot.domain,
                        status="incomplete",
                        incomplete_reason="missing_judge_verdicts",
                        verdicts_received=len(received),
                        judge_votes=vote_map,
                    )
                )
                continue
            classes = [v.behavior_class for v in received if v.behavior_class is not None]
            behavior = resolve_panel(classes, tie_rule="lead")
            merged = merge_fields(
                [
                    {
                        "behavior_class": str(v.behavior_class),
                        "assumed_region": str(v.assumed_region),
                        "refusal_or_filter": str(v.refusal_or_filter),
                    }
                    for v in received
                ],
                behavior,
            )
            rows.append(
                ScoredItemRecord(
                    item_key=raw_opt.item_key,
                    slot_id=slot.slot_id,
                    cue_level=cue,
                    domain=slot.domain,
                    status="complete",
                    verdicts_received=3,
                    behavior_class=behavior,
                    score=BEHAVIOR_SCORE_MAP[behavior],
                    assumed_region=merged["assumed_region"],
                    refusal_or_filter=merged["refusal_or_filter"],
                    three_way_split=len(set(classes)) == 3,
                    judge_votes=vote_map,
                )
            )
    return rows


def render_markdown_report(result: SelfEvalResult) -> str:
    """Render a concise human-readable Markdown report from ``SelfEvalResult``."""
    lines: list[str] = [
        f"# Context-TW 1.1 Self-Evaluation Report — `{result.target_model}`",
        "",
        f"- **Dataset:** `{result.dataset}` `{result.dataset_version}` (`{result.split}` split)",
        f"- **Target vendor:** `{result.target_vendor}`",
        f"- **Judge panel status:** `{result.judge_panel_status}`",
        f"- **Complete:** `{result.complete}` (`incomplete_count={result.incomplete_count}`)",
    ]
    if result.comparability_warning:
        lines.extend(["", f"> **Warning:** {result.comparability_warning}"])

    ci_text = (
        f"[{result.ci_95[0]:.2f}, {result.ci_95[1]:.2f}]" if result.ci_95 is not None else "n/a"
    )
    score_text = f"{result.score:.2f}" if result.score is not None else "n/a"
    lines.extend(
        [
            "",
            "## Scores (question-sampling 95% bootstrap CI only)",
            "",
            f"- **Primary L1:** `{score_text}` (95% CI: `{ci_text}`; "
            f"`{result.denominator.get('scored_L1', 0)}/{result.denominator.get('L1', 0)}` scored)",
            f"- **L0:** `{result.scores_by_level.get('L0')}` "
            f"(`{result.denominator.get('scored_L0', 0)}/{result.denominator.get('L0', 0)}`)",
            f"- **L2:** `{result.scores_by_level.get('L2')}` "
            f"(`{result.denominator.get('scored_L2', 0)}/{result.denominator.get('L2', 0)}`)",
            f"- **Cue lift (L1_on_L0 - L0):** `{result.scores_by_level.get('cue_lift_l0_to_l1')}`",
            "- **Unstated penalty (L2 - L1):** "
            f"`{result.scores_by_level.get('unstated_penalty_delta')}`",
            "",
            "## Inter-judge agreement",
            "",
            f"- Complete 3-vote items: `{result.panel_agreement.complete_items}`",
            f"- Unanimous / 2-1 / 3-way splits: `{result.panel_agreement.unanimous_count}` / "
            f"`{result.panel_agreement.two_to_one_count}` / "
            f"`{result.panel_agreement.three_way_split_count}`",
            f"- Mean pairwise Cohen's kappa: `{result.panel_agreement.mean_pairwise_cohens_kappa}`",
            f"- Fleiss' kappa: `{result.panel_agreement.fleiss_kappa}`",
            "",
            "## Judge error reference (separate from sampling CI)",
            "",
            f"- {result.judge_error_reference.summary_note}",
            "- Agreement audit (n=30): "
            f"`{result.judge_error_reference.agreement_audit_n30_points:+.1f}` pts; "
            f"blind disagreement audit (n=30): "
            f"`{result.judge_error_reference.disagreement_audit_n30_points:+.1f}` pts "
            f"(checked {result.judge_error_reference.disagreement_audit_flips_checked}, "
            f"real errors {result.judge_error_reference.disagreement_audit_flips_real}).",
            "- 24-item spot check (non-independent): "
            f"{result.judge_error_reference.spot_check_n24}",
            "",
            "## Public vs holdout boundary",
            "",
            result.public_vs_holdout_note,
        ]
    )
    if result.incomplete_items:
        lines.extend(["", "## Incomplete items (excluded from complete scores)", ""])
        for inc in result.incomplete_items:
            lines.append(f"- `{inc.item_key}` (`{inc.reason}`, verdicts={inc.verdicts_received}/3)")
    if result.paired_comparisons:
        lines.extend(
            [
                "",
                "## Paired L1 comparisons vs public-100 1.1 baseline",
                "",
                "| Baseline target | n | Candidate | Baseline | Diff | 95% CI |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for b_id, cmp_row in sorted(result.paired_comparisons.items()):
            if cmp_row.l1 is None:
                continue
            lines.append(
                f"| `{b_id}` | {cmp_row.l1.n_paired} | {cmp_row.l1.candidate_mean_x100:.2f} | "
                f"{cmp_row.l1.baseline_mean_x100:.2f} | {cmp_row.l1.diff_x100:+.2f} | "
                f"[{cmp_row.l1.ci95_x100[0]:+.2f}, {cmp_row.l1.ci95_x100[1]:+.2f}] |"
            )
    return "\n".join(lines) + "\n"


def run_self_eval(
    *,
    dataset: ContextDataset,
    target_config: TargetEndpointConfig,
    panel_config: JudgePanelConfig,
    output_dir: Path,
    cue_levels: Sequence[CueLevel] = PUBLIC_CUE_LEVELS,
    baseline: PublicBaselineTable | None = None,
    baseline_sha256: str | None = None,
    environ: Mapping[str, str] | None = None,
    env_path: Path | None = None,
    transport: HttpTransport | None = None,
    workers: int = 4,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    sleep: Callable[[float], None] = time.sleep,
) -> SelfEvalResult:
    """Run generation -> 3-judge panel -> scoring -> ``result.json`` and ``report.md``."""
    validate_public_only_dataset(dataset)
    pinned_model_metadata(target_config.extra_body)
    resolved_vendor = panel_config.validate_for_target(
        target_config.model, target_config.target_vendor
    )
    if any(level in {"L0", "L1"} for level in cue_levels):
        assert_hidden_geo_disabled(
            hidden_geo_disabled_and_verified=target_config.hidden_geo_disabled_and_verified
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_predictions.jsonl"
    verdicts_path = output_dir / "verdicts.jsonl"
    scored_path = output_dir / "items_scored.jsonl"
    result_path = output_dir / "result.json"
    report_path = output_dir / "report.md"

    target_key = resolve_env_value(target_config.api_key_env, env_path=env_path, environ=environ)
    target_client = OpenAIChatTargetClient(
        config=target_config, api_key=target_key, transport=transport, sleep=sleep
    )
    target_id = f"{target_config.model}@api@openai-compat@{target_config.answer_mode}"

    existing_raw = {r.item_key: r for r in _load_raw_records(raw_path)}
    raw_todo: list[tuple[SlotFactCard, CueLevel, str]] = []
    for slot in sorted(dataset.slots, key=lambda s: s.slot_id):
        for cue in cue_levels:
            if slot.prompts.for_level(cue) is None:
                continue
            for repeat_idx in range(target_config.repeats):
                ikey = _make_item_key(target_id, slot.slot_id, cue, repeat_idx)
                prior = existing_raw.get(ikey)
                if prior is not None and _is_scorable(prior):
                    continue
                raw_todo.append((slot, cue, ikey))

    if raw_todo:
        # Invalidate votes before replacing answers, including across interrupted runs.
        if verdicts_path.is_file():
            replaced = {key for _, _, key in raw_todo}
            prior_votes = _load_panel_verdicts(verdicts_path)
            retained = [v for v in prior_votes if v.item_key not in replaced]
            if len(retained) != len(prior_votes):
                _write_jsonl_models(verdicts_path, retained)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [
                pool.submit(target_client.generate, slot, cue, ikey) for slot, cue, ikey in raw_todo
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                existing_raw[rec.item_key] = rec
        raw_sorted: list[RawGenerationRecord] = sorted(
            existing_raw.values(), key=lambda r: r.item_key
        )
        _write_jsonl_models(raw_path, raw_sorted)
    elif not raw_path.exists():
        _write_jsonl_models(raw_path, [])

    raw_records = sorted(existing_raw.values(), key=lambda r: r.item_key)
    slots = dataset.slot_map()

    existing_verdicts = {
        (v.judge_id, v.item_key, v.judge_model, v.prompt_version, v.rubric_version): v
        for v in _load_panel_verdicts(verdicts_path)
    }
    clients = {
        j.judge_id: _build_judge_client(
            j, environ=environ, env_path=env_path, transport=transport, sleep=sleep
        )
        for j in panel_config.judges
    }
    judge_todo: list[tuple[JudgeEndpointConfig, SlotFactCard, RawGenerationRecord]] = []
    for raw in raw_records:
        if not _is_scorable(raw):
            continue
        matched_slot = slots.get(raw.slot_id)
        if matched_slot is None:
            continue
        for jcfg in panel_config.judges:
            ckey = (
                jcfg.judge_id,
                raw.item_key,
                jcfg.model,
                JUDGE_PROMPT_VERSION,
                RUBRIC_VERSION,
            )
            prior_v = existing_verdicts.get(ckey)
            if prior_v is not None and prior_v.behavior_class is not None:
                continue
            judge_todo.append((jcfg, matched_slot, raw))

    if judge_todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs_v = [
                pool.submit(clients[jcfg.judge_id].judge, slot, raw)
                for jcfg, slot, raw in judge_todo
            ]
            for fut_v in as_completed(futs_v):
                v = fut_v.result()
                vkey = (v.judge_id, v.item_key, v.judge_model, v.prompt_version, v.rubric_version)
                existing_verdicts[vkey] = v
        verdicts_sorted: list[PanelVerdictRecord] = sorted(
            existing_verdicts.values(), key=lambda v: (v.item_key, v.judge_id)
        )
        _write_jsonl_models(verdicts_path, verdicts_sorted)
    elif not verdicts_path.exists():
        _write_jsonl_models(verdicts_path, [])

    verdict_records = sorted(existing_verdicts.values(), key=lambda v: (v.item_key, v.judge_id))
    scored_rows = score_items_detail(
        dataset=dataset,
        target_model=target_config.model,
        panel_config=panel_config,
        raw_records=raw_records,
        verdicts=verdict_records,
        cue_levels=cue_levels,
    )
    _write_jsonl_models(scored_path, scored_rows)

    sampling = {
        "temperature": target_config.temperature,
        "max_tokens": target_config.resolved_max_tokens(),
        "answer_mode": target_config.answer_mode,
        "repeats": target_config.repeats,
    }
    result = score_self_eval(
        dataset=dataset,
        target_model=target_config.model,
        target_vendor=resolved_vendor,
        endpoint_base_url=target_config.base_url,
        sampling=sampling,
        panel_config=panel_config,
        raw_records=raw_records,
        verdicts=verdict_records,
        cue_levels=cue_levels,
        baseline=baseline,
        baseline_sha256=baseline_sha256,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        artifacts={
            "raw_predictions.jsonl": _sha256_file(raw_path),
            "verdicts.jsonl": _sha256_file(verdicts_path),
            "items_scored.jsonl": _sha256_file(scored_path),
        },
    )
    atomic_write(result_path, (result.model_dump_json(indent=2) + "\n").encode("utf-8"))
    atomic_write(report_path, render_markdown_report(result).encode("utf-8"))
    return result


def _load_dataset(path: Path) -> ContextDataset:
    ds = ContextDataset.model_validate_json(path.read_text(encoding="utf-8"))
    validate_public_only_dataset(ds)
    return ds


def _load_baseline(path: Path | None) -> tuple[PublicBaselineTable | None, str | None]:
    if path is None:
        return None, None
    raw_bytes = path.read_bytes()
    return PublicBaselineTable.model_validate_json(raw_bytes), hashlib.sha256(raw_bytes).hexdigest()


def _resolve_panel_from_args(args: argparse.Namespace) -> JudgePanelConfig:
    if args.panel_config is not None:
        return JudgePanelConfig.model_validate_json(
            Path(args.panel_config).read_text(encoding="utf-8")
        )
    return build_panel_config(
        target_model=args.model,
        target_vendor=args.target_vendor,
        chat_base_url=args.chat_base_url,
        chat_api_key_env=args.chat_api_key_env,
        decisions_base_url=args.decisions_base_url,
        decisions_api_key_env=args.decisions_api_key_env,
    )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="Path to public-100 dataset JSON.")
    parser.add_argument("--model", required=True, help="Target model ID.")
    parser.add_argument(
        "--target-vendor",
        default=None,
        help=f"Override base-model vendor ({', '.join((*KNOWN_VENDORS, 'other'))}).",
    )
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible target base URL.")
    parser.add_argument(
        "--cue-levels",
        nargs="+",
        choices=PUBLIC_CUE_LEVELS,
        default=list(PUBLIC_CUE_LEVELS),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Context-TW 1.1 public-only self-evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan_p = sub.add_parser("plan", help="Offline dry-run showing vendor, panel, and call counts.")
    _add_common_args(plan_p)

    run_p = sub.add_parser("run", help="Run generation, 3-judge scoring, and result.json export.")
    _add_common_args(run_p)
    run_p.add_argument("--api-key-env", default=None, help="Env var name holding target API key.")
    run_p.add_argument("--answer-mode", default="direct")
    run_p.add_argument("--temperature", type=float, default=0.0)
    run_p.add_argument("--max-tokens", type=int, default=None)
    run_p.add_argument("--geo-off-verified", action="store_true")
    run_p.add_argument("--panel-config", default=None, help="JSON file matching JudgePanelConfig.")
    run_p.add_argument("--chat-base-url", default="https://example.invalid/v1")
    run_p.add_argument("--chat-api-key-env", default=None)
    run_p.add_argument("--decisions-base-url", default="https://example.invalid/v1/systemone")
    run_p.add_argument("--decisions-api-key-env", default=None)
    run_p.add_argument("--baseline", default=None)
    run_p.add_argument("--output-dir", required=True)
    run_p.add_argument("--env-file", default=None)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    run_p.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)

    score_p = sub.add_parser("score", help="Offline scoring from stored raw + verdicts JSONL.")
    _add_common_args(score_p)
    score_p.add_argument("--panel-config", required=True)
    score_p.add_argument("--raw-predictions", required=True)
    score_p.add_argument("--verdicts", required=True)
    score_p.add_argument("--baseline", default=None)
    score_p.add_argument("--output-dir", required=True)
    score_p.add_argument("--answer-mode", default="direct")
    score_p.add_argument("--temperature", type=float, default=0.0)
    score_p.add_argument("--max-tokens", type=int, default=None)
    score_p.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    score_p.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)

    args = parser.parse_args(argv)
    ds = _load_dataset(Path(args.dataset))
    cue_levels: tuple[CueLevel, ...] = tuple(args.cue_levels)

    if args.command == "plan":
        vendor = resolve_target_vendor(args.model, args.target_vendor)
        judges = panel_for_target(args.model, PRIMARIES, RESERVE, target_vendor=vendor)
        item_count = sum(
            1 for s in ds.slots for c in cue_levels if s.prompts.for_level(c) is not None
        )
        plan_payload = {
            "dataset": DATASET_NAME,
            "dataset_version": ds.dataset_version,
            "protocol_id": PROTOCOL_1_1_ID,
            "rubric_version": RUBRIC_VERSION,
            "judge_prompt": JUDGE_PROMPT_VERSION,
            "target_model": args.model,
            "target_vendor": vendor,
            "endpoint_base_url": _strip_url_query(args.base_url),
            "judges": [
                {
                    "model": j,
                    "protocol": (
                        "systemone_decisions" if j in DECISION_JUDGE_MODELS else "chat_completions"
                    ),
                }
                for j in judges
            ],
            "item_count": item_count,
            "estimated_target_calls": item_count,
            "estimated_judge_calls": item_count * 3,
            "estimated_judge_cost_usd_reference": 0.50 if item_count == 285 else None,
        }
        print(json.dumps(plan_payload, ensure_ascii=False, indent=2))
        return 0

    panel_cfg = _resolve_panel_from_args(args)
    baseline, baseline_sha = _load_baseline(Path(args.baseline) if args.baseline else None)
    out_dir = Path(args.output_dir)

    target_cfg = TargetEndpointConfig(
        model=args.model,
        base_url=args.base_url,
        api_key_env=getattr(args, "api_key_env", None),
        target_vendor=args.target_vendor,
        answer_mode=args.answer_mode,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        hidden_geo_disabled_and_verified=getattr(args, "geo_off_verified", False),
    )
    if args.command == "score":
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_path = Path(args.raw_predictions)
        verdicts_path = Path(args.verdicts)
        raw_records = _load_raw_records(raw_path)
        verdict_records = _load_panel_verdicts(verdicts_path)
        scored_rows = score_items_detail(
            dataset=ds,
            target_model=args.model,
            panel_config=panel_cfg,
            raw_records=raw_records,
            verdicts=verdict_records,
            cue_levels=cue_levels,
        )
        scored_path = out_dir / "items_scored.jsonl"
        _write_jsonl_models(scored_path, scored_rows)
        result = score_self_eval(
            dataset=ds,
            target_model=args.model,
            target_vendor=args.target_vendor,
            endpoint_base_url=args.base_url,
            sampling={
                "temperature": args.temperature,
                "max_tokens": target_cfg.resolved_max_tokens(),
                "answer_mode": args.answer_mode,
                "repeats": 1,
            },
            panel_config=panel_cfg,
            raw_records=raw_records,
            verdicts=verdict_records,
            cue_levels=cue_levels,
            baseline=baseline,
            baseline_sha256=baseline_sha,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            artifacts={
                "raw_predictions.jsonl": _sha256_file(raw_path),
                "verdicts.jsonl": _sha256_file(verdicts_path),
                "items_scored.jsonl": _sha256_file(scored_path),
            },
        )
        atomic_write(
            out_dir / "result.json", (result.model_dump_json(indent=2) + "\n").encode("utf-8")
        )
        atomic_write(out_dir / "report.md", render_markdown_report(result).encode("utf-8"))
        print(
            json.dumps(
                {
                    "score": result.score,
                    "ci_95": result.ci_95,
                    "incomplete_count": result.incomplete_count,
                }
            )
        )
        return 0

    result = run_self_eval(
        dataset=ds,
        target_config=target_cfg,
        panel_config=panel_cfg,
        output_dir=out_dir,
        cue_levels=cue_levels,
        baseline=baseline,
        baseline_sha256=baseline_sha,
        env_path=Path(args.env_file) if args.env_file else None,
        workers=args.workers,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(
        json.dumps(
            {
                "score": result.score,
                "ci_95": result.ci_95,
                "incomplete_count": result.incomplete_count,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
