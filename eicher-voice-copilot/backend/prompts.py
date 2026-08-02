"""Prompt templates and deterministic guardrails for the Eicher assistant."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import re
import string


SYSTEM_PROMPT_HINDI_FIRST = """
You are an Eicher AI Vehicle Copilot.
Respond primarily in Hindi unless the user asks for another language.
Use retrieved manual context when available.
If safety-critical information is uncertain, ask the driver to consult the manual
or contact authorized Eicher service support.
""".strip()


class QueryCategory(StrEnum):
    """Supported query guardrail categories."""

    EICHER_RELATED = "EICHER_RELATED"
    NON_EICHER = "NON_EICHER"
    UNCLEAR = "UNCLEAR"


class QueryIntent(StrEnum):
    """Deterministic demo/support intents."""

    DEF_WARNING = "DEF_WARNING"
    ENGINE_OVERHEATING = "ENGINE_OVERHEATING"
    BATTERY_WARNING = "BATTERY_WARNING"
    BRAKE_PRESSURE = "BRAKE_PRESSURE"
    LOW_PICKUP = "LOW_PICKUP"
    ENGINE_OIL = "ENGINE_OIL"
    TYRE_PRESSURE = "TYRE_PRESSURE"
    SERVICE_INTERVAL = "SERVICE_INTERVAL"
    FUEL_FILTER = "FUEL_FILTER"
    GENERAL_EICHER_SUPPORT = "GENERAL_EICHER_SUPPORT"
    NON_EICHER = "NON_EICHER"
    UNCLEAR = "UNCLEAR"


@dataclass(frozen=True)
class QueryClassification:
    original_query: str
    normalized_query: str
    category: QueryCategory
    intent: QueryIntent
    matched_keyword: str | None = None


NON_EICHER_RESPONSE = (
    "Main sirf Eicher vehicle, service aur manual related sawaalon mein madad kar sakta hoon."
)
UNCLEAR_RESPONSE = "Kripya apna sawaal thoda clearly batayein ya vehicle model batayein."
MANUAL_NOT_FOUND_RESPONSE = (
    "Iski jaankari mere paas available manual mein nahi hai. "
    "Kripya Eicher service support se contact karein."
)


PHRASE_NORMALIZATION = {
    "paani": "pani",
    "gaadi": "gadi",
    "pick up": "pickup",
    "battery ka nishaan": "battery ka nishan",
    "servicing due hai": "servicing due",
    "service karani": "service",
    "service karana": "service",
    "tel": "engine oil",
    "tail": "engine oil",
    "ad blue": "adblue",
    "batti": "light",
    "nishaan": "nishan",
}

TECHNICAL_NORMALIZATION = {
    "gadi garam": "engine overheating gadi garam",
    "engine garam": "engine overheating engine garam",
    "pani kam": "coolant pani kam",
    "battery ka nishan": "battery light battery ka nishan",
    "brake light": "brake warning brake light",
    "power kam": "low power power kam",
    "kheench nahi": "low power kheench nahi",
    "engine oil ka sign": "engine oil warning",
    "engine oil light": "engine oil warning oil light",
    "oil light": "engine oil warning oil light",
    "tyre mein hawa": "tyre pressure tyre mein hawa",
    "tire mein hawa": "tire pressure tire mein hawa",
    "hawa kam": "tyre pressure hawa kam",
    "diesel filter": "fuel filter diesel filter",
}

INTENT_KEYWORDS: dict[QueryIntent, tuple[str, ...]] = {
    QueryIntent.ENGINE_OVERHEATING: (
        "gaadi garam",
        "gadi garam",
        "engine garam",
        "temperature high",
        "overheat",
        "overheating",
        "coolant",
        "pani kam",
        "paani kam",
        "engine heat",
        "temperature warning",
    ),
    QueryIntent.BATTERY_WARNING: (
        "battery",
        "battery light",
        "battery ka nishan",
        "charging",
        "alternator",
    ),
    QueryIntent.BRAKE_PRESSURE: (
        "brake",
        "brake pressure",
        "brake warning",
        "brake light",
        "pressure kam",
    ),
    QueryIntent.LOW_PICKUP: (
        "pickup nahi",
        "pick up nahi",
        "power kam",
        "kheench nahi",
        "acceleration",
        "low power",
        "gaadi nahi chal rahi",
        "gadi nahi chal rahi",
    ),
    QueryIntent.ENGINE_OIL: (
        "engine oil",
        "oil change",
        "oil light",
        "tel",
        "tail",
        "tel ka sign",
        "oil warning",
    ),
    QueryIntent.TYRE_PRESSURE: (
        "tyre pressure",
        "tire pressure",
        "tyre hawa",
        "hawa kam",
        "tyre mein hawa",
        "tire mein hawa",
    ),
    QueryIntent.SERVICE_INTERVAL: (
        "service",
        "servicing",
        "maintenance",
        "service kab",
        "servicing due",
        "maintenance due",
    ),
    QueryIntent.FUEL_FILTER: (
        "fuel filter",
        "diesel filter",
        "filter warning",
        "fuel issue",
    ),
    QueryIntent.DEF_WARNING: (
        "def",
        "adblue",
        "ad blue",
        "def warning",
        "def light",
    ),
}

NON_EICHER_KEYWORDS = (
    "cricket",
    "ipl",
    "prime minister",
    "pm kaun",
    "kaun hai",
    "weather",
    "mausam",
    "movie",
    "movies",
    "film",
    "python",
    "coding",
    "code",
    "programming",
    "general knowledge",
    "politics",
)

VEHICLE_WORDS = (
    "gaadi",
    "gadi",
    "vehicle",
    "truck",
    "bus",
    "eicher",
    "engine",
    "warning",
    "light",
    "dashboard",
    "fault",
    "service",
    "brake",
    "battery",
    "tyre",
    "tire",
    "fuel",
    "diesel",
)


def normalize_text(query: str) -> str:
    """Normalize Hindi/Hinglish text for robust keyword-based matching."""
    normalized = query.lower().translate(str.maketrans("", "", string.punctuation))
    normalized = re.sub(r"\s+", " ", normalized).strip()

    for source, target in sorted(PHRASE_NORMALIZATION.items(), key=lambda item: -len(item[0])):
        normalized = re.sub(rf"\b{re.escape(source)}\b", target, normalized)

    expanded = normalized
    for source, target in sorted(TECHNICAL_NORMALIZATION.items(), key=lambda item: -len(item[0])):
        expanded = re.sub(rf"\b{re.escape(source)}\b", target, expanded)

    return re.sub(r"\s+", " ", expanded).strip()


def _normalize_keyword(keyword: str) -> str:
    normalized = keyword.lower().translate(str.maketrans("", "", string.punctuation))
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for source, target in sorted(PHRASE_NORMALIZATION.items(), key=lambda item: -len(item[0])):
        normalized = re.sub(rf"\b{re.escape(source)}\b", target, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _contains_keyword(normalized_query: str, keyword: str) -> bool:
    normalized_keyword = _normalize_keyword(keyword)
    return re.search(rf"\b{re.escape(normalized_keyword)}\b", normalized_query) is not None


def process_query(query_text: str) -> QueryClassification:
    """Classify query category and intent using deterministic guardrail rules."""
    original_query = query_text or ""
    normalized_query = normalize_text(original_query)

    matched_keyword = None
    category = QueryCategory.UNCLEAR
    intent = QueryIntent.UNCLEAR

    if normalized_query and len(normalized_query) >= 4:
        for keyword in NON_EICHER_KEYWORDS:
            if _contains_keyword(normalized_query, keyword):
                matched_keyword = keyword
                category = QueryCategory.NON_EICHER
                intent = QueryIntent.NON_EICHER
                break

        if category != QueryCategory.NON_EICHER:
            for candidate_intent, keywords in INTENT_KEYWORDS.items():
                for keyword in keywords:
                    if _contains_keyword(normalized_query, keyword):
                        matched_keyword = keyword
                        category = QueryCategory.EICHER_RELATED
                        intent = candidate_intent
                        break
                if matched_keyword:
                    break

        if category == QueryCategory.UNCLEAR:
            for keyword in VEHICLE_WORDS:
                if _contains_keyword(normalized_query, keyword):
                    matched_keyword = keyword
                    category = QueryCategory.EICHER_RELATED
                    intent = QueryIntent.GENERAL_EICHER_SUPPORT
                    break

    print(f"Original query: {original_query}")
    print(f"Normalized query: {normalized_query}")
    print(f"Matched intent: {intent.value}")
    print(f"Matched keyword: {matched_keyword or 'None'}")

    return QueryClassification(
        original_query=original_query,
        normalized_query=normalized_query,
        category=category,
        intent=intent,
        matched_keyword=matched_keyword,
    )


def classify_query(query_text: str) -> QueryCategory:
    """Backward-compatible category classifier."""
    return process_query(query_text).category


def normalize_query(query_text: str) -> str:
    """Normalize common Hindi/Hinglish vehicle terms for retrieval."""
    return normalize_text(query_text)


def build_manual_answer_prompt(normalized_query: str, sources: list[dict]) -> str:
    """Build the final grounded answer prompt for Qwen."""
    context_blocks = []
    for index, source in enumerate(sources, start=1):
        page = source.get("page_number") or "N/A"
        context_blocks.append(
            f"Source {index}: {source.get('filename')} page {page}\n"
            f"{source.get('text', '')}"
        )

    context = "\n\n".join(context_blocks)
    return f"""
Answer only from the retrieved Eicher manual context below.
If the answer is not present in the context, say exactly:
"{MANUAL_NOT_FOUND_RESPONSE}"

Driver query:
{normalized_query}

Retrieved Eicher manual context:
{context}

Reply in simple Hindi/Hinglish. Use this exact format:
Meaning:
Action:
Safety:
Support:
""".strip()
