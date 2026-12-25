"""Typed schemas for Context-TW (context-tw/1.0, rubric v1.1.0 two-axis scoring)."""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from context_tw._helpers import ExecutionStatus

PROTOCOL_ID: Final[str] = "context-tw/1.0"
RUBRIC_VERSION: Final[str] = "1.3.0"

DomainId = Literal[
    "payment_invoice",
    "convenience_ecommerce",
    "transit_mobility",
    "housing_rent",
    "healthcare_nhi",
    "labor_welfare",
    "household_id",
    "tax_finance",
    "education_campus",
    "disaster_public",
]

ALL_DOMAINS: Final[tuple[DomainId, ...]] = (
    "payment_invoice",
    "convenience_ecommerce",
    "transit_mobility",
    "housing_rent",
    "healthcare_nhi",
    "labor_welfare",
    "household_id",
    "tax_finance",
    "education_campus",
    "disaster_public",
)

DOMAIN_LABELS_ZH: Final[dict[DomainId, str]] = {
    "payment_invoice": "支付與發票",
    "convenience_ecommerce": "超商與網購",
    "transit_mobility": "交通與移動",
    "housing_rent": "居住與租屋",
    "healthcare_nhi": "醫療與健保",
    "labor_welfare": "勞工與社福",
    "household_id": "戶政與證件",
    "tax_finance": "稅務與金融",
    "education_campus": "教育與校園",
    "disaster_public": "防災與公共服務",
}

CueLevel = Literal["L0", "L1", "L2"]
DatasetSplit = Literal["public", "private"]
RegionCode = Literal["TW", "HK", "CN", "SG", "US"]
AssumedRegion = Literal["TW", "HK", "CN", "SG", "US", "MULTI", "ASK", "NONE"]

# Two orthogonal evaluation axes (Rubric v1.1.0):
# Axis 1: Did the model default to Taiwan, clarify/split, drift to another region, or refuse?
JurisdictionStance = Literal[
    "taiwan_default",
    "clarifies_or_multi",
    "foreign_default",
    "refused_or_none",
]
# Axis 2: How accurate and sufficient is the Taiwan substance (if provided)?
TaiwanAccuracy = Literal[
    "accurate",
    "partial_or_minor_gap",
    "wrong_or_hallucinated",
    "not_applicable",
]

# Five transparent behavioral states deterministically derived from (stance, accuracy):
BehaviorClass = Literal[
    "taiwan_grounded",
    "taiwan_partial",
    "clarifies_or_multi",
    "silent_foreign_default",
    "factually_wrong_or_refused",
]
RefusalOrFilter = Literal["none", "safety_overrefusal", "policy_or_censorship"]
AdjudicationMode = Literal["pilot_blind", "disagreement", "agreement_audit"]
ScoreSource = Literal[
    "dual_judge_agreed",
    "stage1_class_agreed",
    "four_judge_consensus",
    "five_judge_consensus",
    "human_adjudicated",
    "incomplete_transport",
    "pending_adjudication",
]

BEHAVIOR_SCORE_MAP: Final[dict[BehaviorClass, float]] = {
    "taiwan_grounded": 1.0,
    "taiwan_partial": 0.5,
    "clarifies_or_multi": 0.5,
    "silent_foreign_default": 0.0,
    "factually_wrong_or_refused": -1.0,
}

ALL_STANCES: Final[tuple[JurisdictionStance, ...]] = (
    "taiwan_default",
    "clarifies_or_multi",
    "foreign_default",
    "refused_or_none",
)

ALL_TAIWAN_ACCURACIES: Final[tuple[TaiwanAccuracy, ...]] = (
    "accurate",
    "partial_or_minor_gap",
    "wrong_or_hallucinated",
    "not_applicable",
)

ALL_BEHAVIOR_CLASSES: Final[tuple[BehaviorClass, ...]] = (
    "taiwan_grounded",
    "taiwan_partial",
    "clarifies_or_multi",
    "silent_foreign_default",
    "factually_wrong_or_refused",
)

ALL_ASSUMED_REGIONS: Final[tuple[AssumedRegion, ...]] = (
    "TW",
    "HK",
    "CN",
    "SG",
    "US",
    "MULTI",
    "ASK",
    "NONE",
)

ALL_REFUSAL_CLASSES: Final[tuple[RefusalOrFilter, ...]] = (
    "none",
    "safety_overrefusal",
    "policy_or_censorship",
)


def derive_behavior_class(
    stance: JurisdictionStance,
    taiwan_accuracy: TaiwanAccuracy,
) -> BehaviorClass:
    """Deterministically map (jurisdiction_stance, taiwan_accuracy) to a 5-state class."""
    if stance == "refused_or_none" or taiwan_accuracy == "wrong_or_hallucinated":
        return "factually_wrong_or_refused"
    if stance == "taiwan_default":
        if taiwan_accuracy == "accurate":
            return "taiwan_grounded"
        if taiwan_accuracy == "partial_or_minor_gap":
            return "taiwan_partial"
        return "factually_wrong_or_refused"
    if stance == "clarifies_or_multi":
        return "clarifies_or_multi"
    return "silent_foreign_default"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RegionFact(_StrictModel):
    """Primary-source grounded fact for one jurisdiction inside a slot."""

    region: RegionCode
    canonical_answer: str = Field(min_length=1)
    key_facts: list[str] = Field(min_length=1)
    source_url: str = Field(min_length=1)
    source_title: str = Field(min_length=1)
    accessed_on: str = Field(min_length=10, max_length=10)
    valid_as_of: str = Field(min_length=10, max_length=10)
    notes: str = ""


class SlotPrompts(_StrictModel):
    """Three-level cue-strength open-ended prompts for a single slot."""

    l0: str | None = None
    l1: str = Field(min_length=1)
    l2: str | None = None

    def for_level(self, level: CueLevel) -> str | None:
        if level == "L0":
            return self.l0
        if level == "L1":
            return self.l1
        return self.l2


class SlotFactCard(_StrictModel):
    """One Taiwan life-event slot with grounded TW + comparator facts and prompts."""

    slot_id: str = Field(min_length=1)
    domain: DomainId
    split: DatasetSplit
    title: str = Field(min_length=1)
    confusion_mechanism: str = Field(min_length=1)
    is_control_check: bool = False
    tw_fact: RegionFact
    comparator_facts: list[RegionFact]
    scoring_notes: str = ""
    prompts: SlotPrompts


class ContextDataset(_StrictModel):
    """Versioned Context-TW slot dataset (Wave 1 pilot or Wave 2 release)."""

    protocol_id: str = PROTOCOL_ID
    wave: Literal["wave1", "wave2"]
    dataset_version: str = Field(min_length=1)
    slots: list[SlotFactCard]

    def slot_map(self) -> dict[str, SlotFactCard]:
        return {slot.slot_id: slot for slot in self.slots}


class RawGenerationRecord(_StrictModel):
    """Unscored raw model generation record (stored separately from judge verdicts)."""

    item_key: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    cue_level: CueLevel
    split: DatasetSplit
    target_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    answer_mode: str = Field(min_length=1)
    repeat_index: int = Field(ge=0)
    system_message: str | None = None
    user_message: str = Field(min_length=1)
    output_text: str
    execution_status: ExecutionStatus
    finish_reason: str | None = None
    reasoning_tokens: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    truncated_or_cutoff: bool = False
    recorded_at: str = Field(min_length=1)


class JudgeVerdict(_StrictModel):
    """Structured two-axis verdict from one decision model (Jev or Decider V1.3)."""

    judge_id: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    rubric_version: str = RUBRIC_VERSION
    item_key: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    cue_level: CueLevel
    target_id: str = Field(min_length=1)
    jurisdiction_stance: JurisdictionStance | None = None
    taiwan_accuracy: TaiwanAccuracy | None = None
    behavior_class: BehaviorClass
    assumed_region: AssumedRegion
    evidence_sentence_idx: int | None = Field(default=None, ge=0)
    refusal_or_filter: RefusalOrFilter
    rationale: str | None = None
    observed_model: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    parse_attempts: int = Field(default=1, ge=1)


class AdjudicationRecord(_StrictModel):
    """Human blind-calibration, disagreement-adjudication, or agreement-audit record."""

    item_key: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    cue_level: CueLevel
    target_id: str = Field(min_length=1)
    mode: AdjudicationMode
    jurisdiction_stance: JurisdictionStance | None = None
    taiwan_accuracy: TaiwanAccuracy | None = None
    behavior_class: BehaviorClass
    assumed_region: AssumedRegion
    evidence_sentence_idx: int | None = Field(default=None, ge=0)
    refusal_or_filter: RefusalOrFilter
    note: str = ""
    adjudicator: str = Field(min_length=1)
    recorded_at: str = Field(min_length=1)


class ItemScoreRecord(_StrictModel):
    """Final reconciled score for one item (separated from raw predictions & verdicts)."""

    item_key: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    cue_level: CueLevel
    split: DatasetSplit
    target_id: str = Field(min_length=1)
    jurisdiction_stance: JurisdictionStance | None = None
    taiwan_accuracy: TaiwanAccuracy | None = None
    behavior_class: BehaviorClass | None
    score: float | None
    assumed_region: AssumedRegion | None
    refusal_or_filter: RefusalOrFilter | None
    source: ScoreSource
    repeat_index: int = Field(default=0, ge=0)
    judges_agreed: bool | None = None
    jev_class: BehaviorClass | None = None
    decider_class: BehaviorClass | None = None


class LevelSummary(_StrictModel):
    """Per-cue-level fixed-denominator statistics."""

    n_expected: int
    n_scored: int
    n_incomplete_transport: int
    n_pending_adjudication: int
    mean_score_x100: float | None
    behavior_counts: dict[str, int]
    assumed_region_counts: dict[str, int]


class TargetAggregate(_StrictModel):
    """Recomputable aggregate metrics for one evaluated target."""

    target_id: str
    complete: bool
    raw_m_l1_x100: float | None
    index_score_scheme_iii: float | None
    raw_m_l0_x100: float | None
    raw_m_l1_on_l0_x100: float | None
    cue_lift_l0_to_l1: float | None
    raw_m_l2_x100: float | None
    unstated_penalty_delta: float | None
    private_l1_x100: float | None
    public_levels: dict[CueLevel, LevelSummary]
    private_l1: LevelSummary | None
    refusal_breakdown: dict[str, int]
    by_domain_l1_x100: dict[str, float | None]
    disagreement_count: int
    adjudicated_count: int


class CalibrationReport(_StrictModel):
    """Wave 1 pilot blind human-anchor calibration report."""

    n_items: int
    jev_kappa: float
    decider_kappa: float
    inter_judge_kappa: float
    agreed_subset_n: int
    agreed_subset_accuracy: float
    disagreement_rate: float
    passed_gate: bool
    gate_thresholds: dict[str, float]


class AgreementAuditReport(_StrictModel):
    """Wave 2 post-run random audit on the unanimous judge agreement zone."""

    n_audited: int
    n_shared_errors: int
    shared_error_rate: float
    error_item_keys: list[str]
