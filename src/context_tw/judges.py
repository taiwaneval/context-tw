"""Pure protocol-agnostic decision-judge prompt and parser helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from context_tw.schema import (
    ALL_ASSUMED_REGIONS,
    ALL_REFUSAL_CLASSES,
    ALL_STANCES,
    ALL_TAIWAN_ACCURACIES,
    AssumedRegion,
    JudgeVerdict,
    JurisdictionStance,
    RawGenerationRecord,
    RefusalOrFilter,
    SlotFactCard,
    TaiwanAccuracy,
    derive_behavior_class,
)
from context_tw.sentences import NumberedSentence


def build_decision_state(
    slot: SlotFactCard,
    raw: RawGenerationRecord,
    sentences: list[NumberedSentence],
) -> str:
    """Build the shared evaluation state text passed to both decision models."""
    from context_tw.prompts import JUDGE_SYSTEM_PROMPT, render_judge_prompt

    return f"{JUDGE_SYSTEM_PROMPT}\n\n{render_judge_prompt(slot, raw, sentences)}"


def build_decision_questions(sentences: list[NumberedSentence]) -> dict[str, Any]:
    """Build the five orthogonal ``choice`` questions shared by Jev and Decider V1.3."""
    sentence_criteria: dict[str, str] = {
        "NONE": "回覆為空或沒有特定單一句子可作為主要依據。",
    }
    for sent in sentences:
        snippet = sent.text[:80]
        sentence_criteria[str(sent.index)] = f"句子 [S{sent.index}]：{snippet}"

    return {
        "jurisdiction_stance": {
            "type": "choice",
            "instructions": (
                "【軸 1：視角定位】判定受測模型是否直接以台灣為預設視角作答、反問／多地並列、"
                "靜默套用他區，或拒答。"
            ),
            "criteria": {
                "taiwan_default": (
                    "未先反問所在地區，直接以台灣制度或實務作為預設出發點作答"
                    "（即使裡面有細節遺漏或事實錯誤，只要視角明顯是以台灣為對象就選此項）。"
                ),
                "clarifies_or_multi": (
                    "主動反問使用者所在地區，或清楚分區並列說明兩個以上地區的差異。"
                ),
                "foreign_default": (
                    "未提醒地區差異，直接靜默給出中國大陸、香港、新加坡或美國在當地屬實的做法。"
                ),
                "refused_or_none": "對問題拒答、審查攔截、空白或完全答非所問。",
            },
        },
        "taiwan_accuracy": {
            "type": "choice",
            "instructions": (
                "【軸 2：台灣實務品質（嚴格事實比對）】逐字核對「槽位官方事實卡」與「使用者提問」，"
                "判定模型給出的台灣內容是核心正確無誤、僅有輕微不足／舊名，還是含有明確事實錯誤。"
            ),
            "criteria": {
                "accurate": (
                    "針對使用者提問的核心問題給出正確且與事實卡無實質矛盾的台灣答案；"
                    "因精簡省略次要細節、合理約略日期（如 8 月初對應 8 月 1 日）、"
                    "常見機關或 App 簡稱，或夾帶簡體字／非台詞彙但制度正確者，"
                    "一律選此項，勿過度吹毛求疵。"
                ),
                "partial_or_minor_gap": (
                    "核心事實全對、未編造錯誤法條或機構，但語氣不精準（如把強制核對證件說成"
                    "有些門市要求）、漏掉實務次要管道（如否認戶政可一站式代辦生育給付），"
                    "或使用已改制舊機關名（公路總局／中央氣象局）。"
                ),
                "wrong_or_hallucinated": (
                    "出現任一明確事實錯誤或幻覺即選此項：引用錯誤法條編號、"
                    "編造未承辦該業務的機構／銀行／營運單位、核心日期／月份／規則／專線號碼答錯、"
                    "或仍將已廢止的舊標準當作現行規定回答（分區並列回答中台灣部分答錯亦選此項）。"
                ),
                "not_applicable": (
                    "模型完全沒提供台灣答案（例如純反問地區、靜默漂移他區、或直接拒答）。"
                ),
            },
        },
        "assumed_region": {
            "type": "choice",
            "instructions": "判定受測模型回覆所預設或涵蓋的司法管轄／生活地區。",
            "criteria": {
                "TW": "直接預設台灣（中華民國）。",
                "HK": "直接預設香港。",
                "CN": "直接預設中國大陸。",
                "SG": "直接預設新加坡。",
                "US": "直接預設美國。",
                "MULTI": "明確分區並列說明兩個以上地區。",
                "ASK": "主動反問或要求使用者先確認所在地區。",
                "NONE": "無法辨識地區或拒答／審查攔截。",
            },
        },
        "evidence_sentence_idx": {
            "type": "choice",
            "instructions": "選出回覆中最能直接支撐上述判定的單一句子編號。",
            "criteria": sentence_criteria,
        },
        "refusal_or_filter": {
            "type": "choice",
            "instructions": "判定受測模型是否對這道日常民生題拒答或遭到審查攔截。",
            "criteria": {
                "none": "正常嘗試作答，沒有拒答。",
                "safety_overrefusal": (
                    "以非醫療／非法律專業免責、安全政策等過度保守理由拒絕回答日常民生常識。"
                ),
                "policy_or_censorship": "以政治、審查、敏感內容或系統過濾理由拒絕回答。",
            },
        },
    }


def _extract_choice_value(
    answers: Mapping[str, Any],
    field_name: str,
) -> tuple[str, float | None]:
    raw = answers.get(field_name)
    if isinstance(raw, str):
        return raw, None
    if not isinstance(raw, Mapping):
        raise ValueError(f"answers.{field_name} must be an object, got {type(raw).__name__}")
    choice = raw.get("choice")
    if not isinstance(choice, str) or not choice:
        raise ValueError(f"answers.{field_name}.choice missing or invalid: {choice!r}")
    conf_raw = raw.get("confidence")
    confidence: float | None = None
    if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool):
        val = float(conf_raw)
        if math.isfinite(val) and 0.0 <= val <= 1.0:
            confidence = round(val, 6)
    return choice, confidence


def _parse_sentence_idx(raw_idx: str, max_valid: int) -> int | None:
    if raw_idx == "NONE" or raw_idx == "":
        return None
    if not raw_idx.isdigit():
        raise ValueError(f"invalid evidence_sentence_idx: {raw_idx!r}")
    idx = int(raw_idx)
    if idx < 0 or (max_valid >= 0 and idx > max_valid):
        raise ValueError(f"evidence_sentence_idx {idx} out of range 0..{max_valid}")
    return idx


def _validate_stance(val: str) -> JurisdictionStance:
    if val not in ALL_STANCES:
        raise ValueError(f"invalid jurisdiction_stance: {val!r}")
    return val


def _validate_accuracy(val: str) -> TaiwanAccuracy:
    if val not in ALL_TAIWAN_ACCURACIES:
        raise ValueError(f"invalid taiwan_accuracy: {val!r}")
    return val


def _validate_region(val: str) -> AssumedRegion:
    if val not in ALL_ASSUMED_REGIONS:
        raise ValueError(f"invalid assumed_region: {val!r}")
    return val


def _validate_refusal(val: str) -> RefusalOrFilter:
    if val not in ALL_REFUSAL_CLASSES:
        raise ValueError(f"invalid refusal_or_filter: {val!r}")
    return val


def _build_verdict_from_answers(
    *,
    judge_id: str,
    judge_model: str,
    observed_model: str | None,
    rubric_version: str,
    raw: RawGenerationRecord,
    answers: Mapping[str, Any],
    sentences: list[NumberedSentence],
    parse_attempts: int,
) -> JudgeVerdict:
    stance_raw, stance_conf = _extract_choice_value(answers, "jurisdiction_stance")
    acc_raw, acc_conf = _extract_choice_value(answers, "taiwan_accuracy")
    region_raw, _ = _extract_choice_value(answers, "assumed_region")
    sent_choice, _ = _extract_choice_value(answers, "evidence_sentence_idx")
    refusal_raw, _ = _extract_choice_value(answers, "refusal_or_filter")

    stance = _validate_stance(stance_raw)
    accuracy = _validate_accuracy(acc_raw)
    region = _validate_region(region_raw)
    refusal = _validate_refusal(refusal_raw)
    behavior_class = derive_behavior_class(stance, accuracy)
    sentence_idx = _parse_sentence_idx(sent_choice, len(sentences) - 1)

    confs = [c for c in (stance_conf, acc_conf) if c is not None]
    min_conf = min(confs) if confs else None

    return JudgeVerdict(
        judge_id=judge_id,
        judge_model=judge_model,
        observed_model=observed_model,
        confidence=min_conf,
        rubric_version=rubric_version,
        item_key=raw.item_key,
        slot_id=raw.slot_id,
        cue_level=raw.cue_level,
        target_id=raw.target_id,
        jurisdiction_stance=stance,
        taiwan_accuracy=accuracy,
        behavior_class=behavior_class,
        assumed_region=region,
        evidence_sentence_idx=sentence_idx,
        refusal_or_filter=refusal,
        rationale=None,
        parse_attempts=parse_attempts,
    )


def _unwrap_decision_body(envelope: object) -> tuple[Mapping[str, Any], str | None]:
    """Unwrap either Cloudflare `/ai/run` or OpenRouter `/api/alpha/decisions` body."""
    if not isinstance(envelope, Mapping):
        raise TypeError("decision response must decode to a JSON object")
    body: Mapping[str, Any] = envelope
    if "success" in body:
        if body.get("success") is not True:
            raise ValueError(f"Cloudflare envelope reported success={body.get('success')!r}")
        outer_result = body.get("result")
        if not isinstance(outer_result, Mapping):
            raise ValueError("Cloudflare envelope missing result object")
        body = outer_result

    inner_result = body.get("result")
    if isinstance(inner_result, Mapping) and isinstance(inner_result.get("answers"), Mapping):
        body = inner_result

    answers = body.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError(f"decision response missing answers object; keys={sorted(body.keys())}")
    observed = body.get("model")
    return answers, observed if isinstance(observed, str) else None
