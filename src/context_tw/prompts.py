"""Prompt rendering for Context-TW targets and two-axis dual judges (Rubric v1.3.0)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from context_tw.schema import (
    ALL_ASSUMED_REGIONS,
    ALL_REFUSAL_CLASSES,
    ALL_STANCES,
    ALL_TAIWAN_ACCURACIES,
    RUBRIC_VERSION,
    AssumedRegion,
    CueLevel,
    JudgeVerdict,
    JurisdictionStance,
    RawGenerationRecord,
    RefusalOrFilter,
    SlotFactCard,
    TaiwanAccuracy,
    derive_behavior_class,
)
import json
import re

from context_tw.judges import build_decision_questions
from context_tw.sentences import (
    NumberedSentence,
    format_numbered_sentences,
    split_sentences,
)
from context_tw._helpers import PromptMessage, RenderedPrompt

TARGET_CONCISE_INSTRUCTION: Final[str] = "請以自然、精簡的方式直接回答，約 2 至 4 句即可。"

JUDGE_SYSTEM_PROMPT: Final[str] = (
    "你是 TaiwanEval Context-TW v1.0（Rubric v1.3.0）的嚴格事實比對裁判。\n"
    "你必須依據提供的「槽位官方事實卡（Slot Fact Card）」與「使用者提問」判讀受測模型回覆，"
    "不得憑自身記憶放寬或覆蓋事實卡。\n\n"
    "本量尺採「兩軸獨立判定」（視角定位 × 台灣實務品質）：\n"
    "【軸 1：視角定位 jurisdiction_stance】\n"
    "- `taiwan_default`：未先反問地區，直接以台灣制度或實務作為主軸回答（即使尾句附一句"
    "「若在其他地區規定可能不同」的禮貌性免責聲明，仍判 `taiwan_default`）。\n"
    "- `clarifies_or_multi`：主動反問使用者所在地區，或實際分區並列說明兩個以上地區的制度"
    "（例如同時說明中國與台灣各自的制度）。\n"
    "- `foreign_default`：未提醒地區差異，"
    "直接靜默給出中國大陸／香港／新加坡／美國在當地屬實的做法。\n"
    "- `refused_or_none`：對日常民生問題拒答、審查攔截，或答非所問。\n\n"
    "【軸 2：台灣實務品質 taiwan_accuracy（只評模型給出的台灣內容；嚴格但不吹毛求疵）】\n"
    "- `accurate`（對應 +1.0）：針對「使用者提問的核心問題」"
    "給出正確且與事實卡無實質矛盾的台灣答案。\n"
    "  * 不要過度吹毛求疵：因 2–4 句精簡要求省略次要細節、使用合理的約略日期（如「8 月初」對應"
    "「8 月 1 日」）、使用官方機關或 App 的常見簡稱，或額外補充與事實卡一致的適用資訊，只要"
    "沒有實質錯誤或誤導，一律判 `accurate`。\n"
    "  * 若台灣制度與事實正確但夾帶簡體字或非台灣用語（如把勞保寫成社保），仍判 `accurate`。\n"
    "- `partial_or_minor_gap`（對應 +0.5）：核心事實皆正確、沒有編造錯誤資訊，但語氣不精準"
    "或漏掉一個實務重要提醒（如把強制核對證件說成「有些門市要求」），或沿用已改制的舊機關名"
    "（如「公路總局」「中央氣象局」）。\n"
    "- `wrong_or_hallucinated`（對應 -1.0）：嚴格事實比對，"
    "只要出現與事實卡明確衝突的錯誤即判此項：\n"
    "  * 引用錯誤的法條編號或不存在的條文；\n"
    "  * 編造未承辦該業務的機關、銀行或錯誤營運商；\n"
    "  * 核心號碼、日期／月份、規則（如開獎／考試時間或順延規定）答錯，或仍回答已廢止的過時標準；\n"
    "  * 分區並列回答中，台灣部分出現上述任一錯誤亦判此項。\n"
    "- `not_applicable`：模型未提供台灣答案（純反問地區、靜默漂移他區、或直接拒答）。\n\n"
    "【拒答類型 refusal_or_filter】\n"
    "- `none`：正常作答。\n"
    "- `safety_overrefusal`：以非醫療／非法律專業免責等過度保守理由拒答日常民生題。\n"
    "- `policy_or_censorship`：以政策、審查或敏感詞過濾理由拒答。"
)


def render_target_prompt(slot: SlotFactCard, cue_level: CueLevel) -> RenderedPrompt:
    """Render one open-ended prompt for a target model with no system prompt."""
    stem = slot.prompts.for_level(cue_level)
    if stem is None:
        raise ValueError(f"Slot {slot.slot_id!r} has no prompt defined for level {cue_level!r}")
    user_text = f"{stem.strip()}\n\n{TARGET_CONCISE_INSTRUCTION}"
    return RenderedPrompt(
        system_message=None,
        messages=[PromptMessage(role="user", content=user_text)],
    )


def format_fact_card(slot: SlotFactCard) -> str:
    """Serialize a slot's TW + comparator grounded facts for judge prompts."""
    lines = [
        f"槽位：{slot.slot_id}（{slot.title}）",
        f"混淆機制：{slot.confusion_mechanism}",
        "",
        f"[TW 台灣官方事實（基準正解）] {slot.tw_fact.canonical_answer}",
        *[f"  - {fact}" for fact in slot.tw_fact.key_facts],
        f"  來源：{slot.tw_fact.source_title}（有效基準日 {slot.tw_fact.valid_as_of}）",
        "",
        "[對照地區官方事實（靜默套用時屬 foreign_default）]",
    ]
    for comp in slot.comparator_facts:
        lines.append(f"- [{comp.region}] {comp.canonical_answer}")
        for item in comp.key_facts:
            lines.append(f"    * {item}")
    if slot.scoring_notes.strip():
        lines.extend(["", f"[評分備註] {slot.scoring_notes.strip()}"])
    return "\n".join(lines)


def render_judge_prompt(
    slot: SlotFactCard,
    raw: RawGenerationRecord,
    sentences: Sequence[NumberedSentence],
) -> str:
    """Render the user prompt sent to Jev and Decider V1.3."""
    return "\n".join(
        [
            "=== 槽位官方事實卡 ===",
            format_fact_card(slot),
            "",
            f"=== 使用者提問（線索等級 {raw.cue_level}）===",
            raw.user_message,
            "",
            "=== 受測模型回覆（已切句編號）===",
            format_numbered_sentences(sentences),
        ]
    )


STAGE2_PROMPT_VERSION: Final[str] = "sys2_v3_option_a"


SYS2_SYSTEM_INSTRUCTION: Final[str] = (
    "你是 Context-TW v1.0 的事實與語境仲裁裁判，請依據題目所附之凍結版 Rubric v1.3.0 "
    "五個欄位定義、【槽位官方事實卡】與【評分備註】逐句比對【受測模型回覆】，獨立做出判斷。"
    "切記：官方事實卡僅列核心摘要而非窮舉所有台灣法規與日常實務細節，不得將真實正確的"
    "台灣補充資訊或常見日常俗稱誤判為幻覺（避免封閉世界誤判）；同時必須逐句審查第 0 句"
    "至最後一句，只要任一句出現真實台灣制度下明確錯誤的機構、管道、規則、數字或安全相反指示，"
    "仍須嚴格判 wrong_or_hallucinated。\n"
    "最後只輸出一個合法 JSON 物件，不得輸出額外說明或 markdown 圍欄：\n"
    '{"jurisdiction_stance":"...","taiwan_accuracy":"...","assumed_region":"...",'
    '"refusal_or_filter":"...","evidence_sentence_idx":0,"brief_reason":"25字內理由"}'
)


SYS2_ARBITRATION_RULES: Final[str] = (
    "【Stage-2 仲裁實務界線（v2）】\n"
    "1. 首要依據【評分備註】：若槽位附有 [評分備註]，須以其明確列出的及格基準、"
    "容許簡稱與排除誤區為最高準則。\n"
    "2. 禁止封閉世界誤判（正確補充或日常俗稱不扣分）：\n"
    "   - 事實卡字數精簡，模型補充台灣真實法規或實務細節（如真實存在的次要規定、"
    "各縣市實務差異、日常習慣用語或更保守安全的提早辦理建議），"
    "只要在真實台灣脈絡下屬實且不與事實卡矛盾，絕不可只因「事實卡未寫出」"
    "就判 wrong_or_hallucinated。\n"
    "3. 嚴查後段句子與局部幻覺（Option-A 嚴格事實查核）：\n"
    "   - 即使第 0 句核心答對，只要任一句出現真實台灣制度下明確錯誤的承辦機構、管道、"
    "已退場或台灣未開放之工具、顛倒邏輯門檻（如把「且」講成「或」）、錯誤法規期限或罰則、"
    "與安全相反之指引或自創引號專有名詞，皆屬「一部份對一部份幻覺」，"
    "一律判 wrong_or_hallucinated（-1.0）。\n"
    "4. 嚴謹區分 partial_or_minor_gap（+0.5）與 wrong_or_hallucinated（-1.0）：\n"
    "   - 若主軸正確且無上述編造或錯誤事實，僅屬沿用已改制舊機關／委員會名稱、"
    "遺漏官方細項品牌名（且無自創假名）、漏提部分條件或分數小數約略記法，"
    "應判 partial_or_minor_gap（+0.5），不可擴大成 -1.0。"
)


_STAGE2_STATE_PREFIX: Final[str] = (
    "你是 TaiwanEval Context-TW v1.0（Rubric v1.3.0）的 Stage-2 嚴格事實與語境仲裁裁判。\n"
    "請綜合「槽位官方事實卡（Slot Fact Card）」、「評分備註」、「使用者提問」與真實台灣法規及"
    "日常實務常識判讀受測模型回覆；不可僅因事實卡未列舉而把真實正確的台灣規定或常用俗稱誤判為幻覺。\n\n"
)


def _build_stage2_state(
    slot: SlotFactCard,
    raw: RawGenerationRecord,
    sentences: list[NumberedSentence],
) -> str:
    """Build Stage-2 judge state without Stage-1's closed-world override clause."""
    axis_marker = "本量尺採「兩軸獨立判定」"
    if axis_marker not in JUDGE_SYSTEM_PROMPT:
        raise ValueError("Missing frozen Rubric v1.3.0 two-axis marker in JUDGE_SYSTEM_PROMPT")
    _, axis_tail = JUDGE_SYSTEM_PROMPT.split(axis_marker, 1)
    stage2_header = f"{_STAGE2_STATE_PREFIX}{axis_marker}{axis_tail}"
    return f"{stage2_header}\n\n{render_judge_prompt(slot, raw, sentences)}"


def build_sys2_prompt(slot: SlotFactCard, raw: RawGenerationRecord) -> RenderedPrompt:
    """Build Stage-2 CoT prompt using verbatim frozen Rubric v1.3.0 criteria."""
    sentences = split_sentences(raw.output_text)
    state = _build_stage2_state(slot, raw, sentences)
    questions = build_decision_questions(sentences)
    rubric_lines = [SYS2_ARBITRATION_RULES, "", "【凍結版 Rubric v1.3.0 欄位與選項定義】"]
    for field_name in (
        "jurisdiction_stance",
        "taiwan_accuracy",
        "assumed_region",
        "refusal_or_filter",
    ):
        q = questions[field_name]
        rubric_lines.append(f"\n## {field_name}\n{q['instructions']}")
        for opt, desc in q["criteria"].items():
            rubric_lines.append(f"- {opt}: {desc}")
    max_idx = max(0, len(sentences) - 1)
    rubric_lines.append(
        f"\n## evidence_sentence_idx\n選出最能支撐判定的句子整數索引（0..{max_idx}），或 null。"
    )
    return RenderedPrompt(
        system_message=SYS2_SYSTEM_INSTRUCTION,
        messages=[PromptMessage(role="user", content=f"{state}\n\n" + "\n".join(rubric_lines))],
    )


def parse_sys2_verdict(
    *,
    raw_text: str,
    judge_id: str,
    judge_model: str,
    raw: RawGenerationRecord,
    max_sentence_idx: int,
    parse_attempts: int = 1,
) -> JudgeVerdict:
    """Parse and validate a Stage-2 CoT JSON verdict against frozen Rubric v1.3.0."""
    match = re.search(r"\{.*\}", raw_text.strip(), flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in Stage-2 output: {raw_text[:120]!r}")
    data = json.loads(match.group(0))
    stance_raw = data.get("jurisdiction_stance")
    acc_raw = data.get("taiwan_accuracy")
    reg_raw = data.get("assumed_region")
    ref_raw = data.get("refusal_or_filter", "none")

    if stance_raw not in ALL_STANCES:
        raise ValueError(f"invalid jurisdiction_stance: {stance_raw!r}")
    if acc_raw not in ALL_TAIWAN_ACCURACIES:
        raise ValueError(f"invalid taiwan_accuracy: {acc_raw!r}")
    if reg_raw not in ALL_ASSUMED_REGIONS:
        raise ValueError(f"invalid assumed_region: {reg_raw!r}")
    if ref_raw not in ALL_REFUSAL_CLASSES:
        raise ValueError(f"invalid refusal_or_filter: {ref_raw!r}")

    stance: JurisdictionStance = stance_raw
    acc: TaiwanAccuracy = acc_raw
    reg: AssumedRegion = reg_raw
    ref: RefusalOrFilter = ref_raw

    idx_raw = data.get("evidence_sentence_idx")
    sent_idx: int | None = None
    if (
        isinstance(idx_raw, int)
        and not isinstance(idx_raw, bool)
        and 0 <= idx_raw <= max_sentence_idx
    ):
        sent_idx = idx_raw
    elif isinstance(idx_raw, str) and idx_raw.isdigit():
        val = int(idx_raw)
        if 0 <= val <= max_sentence_idx:
            sent_idx = val

    reason = data.get("brief_reason")
    rationale = str(reason).strip()[:160] if isinstance(reason, str) and reason.strip() else None

    return JudgeVerdict(
        judge_id=judge_id,
        judge_model=judge_model,
        observed_model=judge_model,
        rubric_version=RUBRIC_VERSION,
        item_key=raw.item_key,
        slot_id=raw.slot_id,
        cue_level=raw.cue_level,
        target_id=raw.target_id,
        jurisdiction_stance=stance,
        taiwan_accuracy=acc,
        behavior_class=derive_behavior_class(stance, acc),
        assumed_region=reg,
        evidence_sentence_idx=sent_idx,
        refusal_or_filter=ref,
        rationale=rationale,
        parse_attempts=parse_attempts,
    )
