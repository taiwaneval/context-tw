"""Three-judge panel for Context-TW: voting, same-vendor substitution and metrics.

Pure functions only for voting, same-vendor substitution, bootstrap CIs, and kappa.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final, Literal, TypedDict

from context_tw.schema import BEHAVIOR_SCORE_MAP, BehaviorClass

TieRule = Literal["lead", "median"]


class PairedDiffSummary(TypedDict):
    """Paired per-item bootstrap comparison (candidate minus baseline) in points."""

    n_paired: int
    candidate_mean_x100: float
    baseline_mean_x100: float
    diff_x100: float
    ci95_x100: tuple[float, float]


# The Context-TW 1.1 panel, strongest first: that order breaks ties.
PRIMARIES: Final = ("gemini-decision-2", "claude-haiku-5-5", "mistralai/mistral-5-flash")
RESERVE: Final = "gpt-6-luna-decision"

# First match wins. The vendor is that of the base model, not of whoever fine-tuned it.
_VENDOR_MARKERS: Final[tuple[tuple[str, str], ...]] = (
    ("breeze", "meta"),
    ("gemma", "google"),
    ("gemini", "google"),
    ("gpt-", "openai"),
    ("claude", "anthropic"),
    ("muse", "meta"),
    ("llama", "meta"),
    ("mistral", "mistral"),
    ("jev", "typesafe"),
    ("qwen", "alibaba"),
    ("deepseek", "deepseek"),
    ("glm", "zhipu"),
    ("beam", "reflection"),
)

KNOWN_VENDORS: Final[tuple[str, ...]] = tuple(sorted({v for _, v in _VENDOR_MARKERS}))


def vendor_of(model_id: str) -> str:
    """Return the base model's vendor, refusing ids nobody has classified."""
    low = model_id.lower()
    for marker, vendor in _VENDOR_MARKERS:
        if marker in low:
            return vendor
    raise ValueError(f"unknown vendor for model {model_id!r}")


def resolve_target_vendor(model_id: str, target_vendor: str | None = None) -> str:
    """Resolve target base-model vendor, requiring ``--target-vendor`` when unknown."""
    allowed = (*KNOWN_VENDORS, "other")
    if target_vendor is not None:
        normalized = target_vendor.strip().lower()
        if normalized not in allowed:
            raise ValueError(
                f"invalid --target-vendor {target_vendor!r}; choose from {', '.join(allowed)}"
            )
        return normalized
    try:
        return vendor_of(model_id)
    except ValueError as err:
        raise ValueError(f"{err}; pass --target-vendor with one of: {', '.join(allowed)}") from err


def panel_for_target(
    target_model_id: str,
    primaries: Sequence[str],
    reserve: str,
    *,
    target_vendor: str | None = None,
) -> tuple[str, ...]:
    """Replace the primary that shares a vendor with the target by the reserve."""
    vendors = [vendor_of(judge) for judge in primaries]
    if len(set(vendors)) != len(vendors):
        raise ValueError(f"primary judges must come from distinct vendors: {list(primaries)}")
    target = resolve_target_vendor(target_model_id, target_vendor)
    if target not in vendors:
        return tuple(primaries)
    if vendor_of(reserve) in (*vendors, target):
        raise ValueError(f"reserve {reserve!r} must come from a vendor outside the panel")
    return tuple(reserve if v == target else j for j, v in zip(primaries, vendors, strict=True))


def resolve_panel(
    votes: Sequence[BehaviorClass | None], tie_rule: TieRule = "lead"
) -> BehaviorClass:
    """Majority vote over behaviour classes; ``None`` marks a judge that returned nothing.

    Without a majority, ``lead`` takes the first judge that answered (callers order the
    votes strongest first) and ``median`` takes the class with the middle score.
    """
    cast = [vote for vote in votes if vote is not None]
    if not cast:
        raise ValueError("no verdict from any judge on this item")
    top, count = Counter(cast).most_common(1)[0]
    if count * 2 > len(cast):
        return top
    if tie_rule == "median" and len(cast) % 2 == 1:
        return sorted(cast, key=lambda c: BEHAVIOR_SCORE_MAP[c])[len(cast) // 2]
    return cast[0]


def merge_fields(verdicts: Sequence[Mapping[str, str]], behavior: BehaviorClass) -> dict[str, str]:
    """Region and refusal labels for a panel decision.

    Only judges whose behaviour class won are heard. Among them the commonest label
    wins, and a tie goes to the earliest judge (callers order the panel strongest first).
    """
    backers = [v for v in verdicts if v["behavior_class"] == behavior]
    if not backers:
        raise ValueError(f"no judge voted for {behavior!r}")
    # most_common keeps first-seen order among equal counts, which is the tie rule.
    return {
        field: Counter(v[field] for v in backers).most_common(1)[0][0]
        for field in ("assumed_region", "refusal_or_filter")
    }


def slot_bootstrap_ci(
    scores: Mapping[str, float],
    strata: Mapping[str, str],
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """95% percentile interval, in points, for the mean score over question slots.

    Slots are redrawn with replacement inside their stratum, so the interval covers
    which questions were asked and nothing else: judge error is not in it.
    """
    if not scores:
        raise ValueError("no scores to resample")
    groups: dict[str, list[float]] = {}
    for slot in sorted(scores):
        groups.setdefault(strata[slot], []).append(scores[slot])
    rng = random.Random(seed)
    means = sorted(
        100 * sum(sum(rng.choices(g, k=len(g))) for _, g in sorted(groups.items())) / len(scores)
        for _ in range(resamples)
    )
    return (
        round(means[int(0.025 * resamples)], 2),
        round(means[min(resamples - 1, int(0.975 * resamples))], 2),
    )


def accuracy_metrics(
    rows: Sequence[tuple[str, BehaviorClass | None, BehaviorClass]],
    *,
    weights: Mapping[str, float],
) -> dict[str, float]:
    """Stratum-weighted accuracy of ``(stratum, predicted, reference)`` rows.

    A missing prediction counts as wrong. Score error and bias are in points (score
    x 100) over the items that have a prediction, weighted the same way.
    """
    hit: dict[str, list[float]] = {}
    error: dict[str, list[float]] = {}
    missing = 0
    for stratum, predicted, reference in rows:
        hit.setdefault(stratum, []).append(float(predicted == reference))
        if predicted is None:
            missing += 1
            continue
        delta = 100 * (BEHAVIOR_SCORE_MAP[predicted] - BEHAVIOR_SCORE_MAP[reference])
        error.setdefault(stratum, []).append(delta)

    def weighted(groups: Mapping[str, Sequence[float]]) -> float:
        total = sum(weights[s] for s in groups)
        return sum(weights[s] * sum(v) / len(v) for s, v in groups.items()) / total

    return {
        "accuracy": weighted(hit),
        "score_mae": weighted({s: [abs(x) for x in v] for s, v in error.items()}) if error else 0.0,
        "score_bias": weighted(error) if error else 0.0,
        "missing": missing,
    }


def compute_cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute exact unweighted Cohen's kappa for two aligned label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("label sequences must have equal length")
    n = len(labels_a)
    if n == 0:
        raise ValueError("cannot compute Cohen's kappa on empty sequences")
    po = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a) | set(counts_b)
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def compute_fleiss_kappa(vote_matrix: Sequence[Sequence[str]]) -> float:
    """Compute exact Fleiss' kappa across equal-size judge vote rows."""
    if not vote_matrix:
        raise ValueError("cannot compute Fleiss' kappa on empty matrix")
    n_items = len(vote_matrix)
    n_raters = len(vote_matrix[0])
    if n_raters < 2:
        raise ValueError("Fleiss' kappa requires at least 2 raters per item")
    total_counts: Counter[str] = Counter()
    p_sum = 0.0
    for row in vote_matrix:
        if len(row) != n_raters:
            raise ValueError("all rows in vote_matrix must have the same number of raters")
        counts = Counter(row)
        total_counts.update(counts)
        p_sum += (sum(c * c for c in counts.values()) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = p_sum / n_items
    total_votes = n_items * n_raters
    p_e = sum((c / total_votes) ** 2 for c in total_counts.values())
    if p_e >= 1.0:
        return 1.0 if p_bar >= 1.0 - 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def paired_slot_bootstrap_diff(
    candidate_scores: Mapping[str, float],
    baseline_scores: Mapping[str, float],
    strata: Mapping[str, str],
    *,
    resamples: int = 10_000,
    seed: int = 701,
) -> PairedDiffSummary:
    """Paired domain-stratified bootstrap difference (candidate minus baseline) in points."""
    shared = sorted(set(candidate_scores) & set(baseline_scores))
    if not shared:
        raise ValueError("no overlapping slots for paired comparison")
    groups: dict[str, list[float]] = {}
    for slot in shared:
        groups.setdefault(strata[slot], []).append(candidate_scores[slot] - baseline_scores[slot])
    rng = random.Random(seed)
    diffs = sorted(
        100 * sum(sum(rng.choices(g, k=len(g))) for _, g in sorted(groups.items())) / len(shared)
        for _ in range(resamples)
    )
    cand_mean = round(100 * sum(candidate_scores[s] for s in shared) / len(shared), 2)
    base_mean = round(100 * sum(baseline_scores[s] for s in shared) / len(shared), 2)
    diff_mean = round(
        100 * sum(candidate_scores[s] - baseline_scores[s] for s in shared) / len(shared), 2
    )
    return {
        "n_paired": len(shared),
        "candidate_mean_x100": cand_mean,
        "baseline_mean_x100": base_mean,
        "diff_x100": diff_mean,
        "ci95_x100": (
            round(diffs[int(0.025 * resamples)], 2),
            round(diffs[min(resamples - 1, int(0.975 * resamples))], 2),
        ),
    }
