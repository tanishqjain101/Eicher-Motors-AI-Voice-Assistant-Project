"""Executive demo responses used when local Qwen audio loading is unavailable."""

from __future__ import annotations

from typing import Any

from prompts import NON_EICHER_RESPONSE, UNCLEAR_RESPONSE, QueryIntent, process_query


DEMO_SOURCE = "demo_mode_sample"

DEMO_RESPONSES: dict[QueryIntent, dict[str, str]] = {
    QueryIntent.DEF_WARNING: {
        "matched_question": "DEF warning",
        "answer_text": (
            "Meaning:\n"
            "DEF warning ka matlab DEF level low ho sakta hai ya DEF system mein issue ho sakta hai.\n"
            "Action:\n"
            "Safe jagah par vehicle rok kar dashboard message aur DEF level check karein.\n"
            "Safety:\n"
            "Warning ignore karne se engine power derate ho sakti hai.\n"
            "Support:\n"
            "Warning clear na ho to Eicher authorized service support se contact karein."
        ),
    },
    QueryIntent.ENGINE_OVERHEATING: {
        "matched_question": "Engine overheating",
        "answer_text": (
            "Meaning:\n"
            "Engine overheating coolant level low, radiator airflow, fan issue ya heavy load condition se ho sakti hai.\n"
            "Action:\n"
            "Vehicle ko safe jagah par rok kar engine idle/cool hone dein, coolant level aur dashboard warning check karein.\n"
            "Safety:\n"
            "Hot radiator cap turant na kholein. Steam ya hot coolant se injury ho sakti hai.\n"
            "Support:\n"
            "Temperature normal na ho ya warning repeat ho to Eicher service support se contact karein."
        ),
    },
    QueryIntent.BATTERY_WARNING: {
        "matched_question": "Battery warning",
        "answer_text": (
            "Meaning:\n"
            "Battery warning charging system, alternator belt, wiring ya battery health issue dikha sakti hai.\n"
            "Action:\n"
            "Dashboard message check karein aur battery terminals/belt ko visually inspect karein.\n"
            "Safety:\n"
            "Electrical warning ignore karne se vehicle restart ya running issue aa sakta hai.\n"
            "Support:\n"
            "Authorized Eicher service support se charging system diagnosis karayein."
        ),
    },
    QueryIntent.BRAKE_PRESSURE: {
        "matched_question": "Brake pressure warning",
        "answer_text": (
            "Meaning:\n"
            "Brake pressure warning braking system pressure low ya brake system fault ka signal ho sakta hai.\n"
            "Action:\n"
            "Vehicle ko safe jagah par rok dein aur pressure build hone ka wait karein.\n"
            "Safety:\n"
            "Low brake pressure ke saath vehicle drive na karein.\n"
            "Support:\n"
            "Warning continue ho to Eicher service support ko contact karein."
        ),
    },
    QueryIntent.LOW_PICKUP: {
        "matched_question": "Low pickup",
        "answer_text": (
            "Meaning:\n"
            "Low pickup fuel filter, air restriction, DEF derate ya engine fault se related ho sakta hai.\n"
            "Action:\n"
            "Dashboard warning/fault message check karein aur heavy load driving mein caution rakhein.\n"
            "Safety:\n"
            "Overtaking avoid karein jab tak power issue clear na ho.\n"
            "Support:\n"
            "Issue repeat ho to Eicher service support se diagnosis karayein."
        ),
    },
    QueryIntent.ENGINE_OIL: {
        "matched_question": "Engine oil",
        "answer_text": (
            "Meaning:\n"
            "Engine oil warning oil level, oil pressure ya scheduled oil change se related ho sakti hai.\n"
            "Action:\n"
            "Oil level aur dashboard service reminder check karein. Low oil ho to vehicle operate na karein.\n"
            "Safety:\n"
            "Oil pressure warning ignore karne se engine damage ho sakta hai.\n"
            "Support:\n"
            "Exact oil grade aur change interval ke liye Eicher manual ya authorized service center confirm karein."
        ),
    },
    QueryIntent.TYRE_PRESSURE: {
        "matched_question": "Tyre pressure",
        "answer_text": (
            "Meaning:\n"
            "Tyre pressure low hone se handling, mileage aur tyre life affect ho sakti hai.\n"
            "Action:\n"
            "Vehicle ko safe jagah par rok kar tyre pressure gauge se hawa check karein.\n"
            "Safety:\n"
            "Under-inflated tyre high speed par heat aur failure risk badha sakta hai.\n"
            "Support:\n"
            "Recommended pressure ke liye vehicle tyre placard ya Eicher manual follow karein."
        ),
    },
    QueryIntent.SERVICE_INTERVAL: {
        "matched_question": "Service interval",
        "answer_text": (
            "Meaning:\n"
            "Service interval vehicle model, kilometers, engine hours aur duty cycle par depend karta hai.\n"
            "Action:\n"
            "Dashboard service reminder aur maintenance schedule check karein.\n"
            "Safety:\n"
            "Due service ignore karne se breakdown risk badh sakta hai.\n"
            "Support:\n"
            "Apne Eicher model ke exact interval ke liye authorized service center se confirm karein."
        ),
    },
    QueryIntent.FUEL_FILTER: {
        "matched_question": "Fuel filter",
        "answer_text": (
            "Meaning:\n"
            "Fuel filter warning clogged filter, water in fuel ya diesel quality issue se aa sakti hai.\n"
            "Action:\n"
            "Dashboard message check karein aur poor pickup/jerk symptoms observe karein.\n"
            "Safety:\n"
            "Fuel system issue ignore karne se engine performance aur reliability affect ho sakti hai.\n"
            "Support:\n"
            "Filter inspection/replacement ke liye Eicher service support se contact karein."
        ),
    },
    QueryIntent.GENERAL_EICHER_SUPPORT: {
        "matched_question": "General Eicher support",
        "answer_text": (
            "Meaning:\n"
            "Yeh Eicher vehicle support se related sawaal lag raha hai.\n"
            "Action:\n"
            "Dashboard warning, vehicle model aur symptom details confirm karein.\n"
            "Safety:\n"
            "Safety warning ho to vehicle ko safe jagah par rok kar inspect karein.\n"
            "Support:\n"
            "Specific repair step ke liye Eicher authorized service support se contact karein."
        ),
    },
}


def get_demo_response(query_text: str) -> dict[str, Any]:
    """Return a realistic demo response for common executive-demo scenarios."""
    classification = process_query(query_text)

    if not query_text.strip():
        return {
            "detected_query_text": "",
            "normalized_query": "",
            "answer_text": UNCLEAR_RESPONSE,
            "retrieved_sources": [],
            "intent": QueryIntent.UNCLEAR.value,
            "category": classification.category.value,
            "matched_keyword": None,
        }

    if classification.intent == QueryIntent.NON_EICHER:
        return {
            "detected_query_text": query_text,
            "normalized_query": classification.normalized_query,
            "answer_text": NON_EICHER_RESPONSE,
            "retrieved_sources": [],
            "intent": classification.intent.value,
            "category": classification.category.value,
            "matched_keyword": classification.matched_keyword,
        }

    response = DEMO_RESPONSES.get(
        classification.intent,
        DEMO_RESPONSES[QueryIntent.GENERAL_EICHER_SUPPORT],
    )

    return {
        "detected_query_text": query_text,
        "normalized_query": classification.normalized_query,
        "answer_text": response["answer_text"],
        "retrieved_sources": [
            {
                "source": DEMO_SOURCE,
                "matched_question": response["matched_question"],
                "text": response["answer_text"],
            }
        ],
        "intent": classification.intent.value,
        "category": classification.category.value,
        "matched_keyword": classification.matched_keyword,
    }
