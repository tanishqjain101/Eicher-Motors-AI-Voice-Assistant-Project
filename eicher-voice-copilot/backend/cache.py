"""Small deterministic cache for common Eicher driver questions."""

from __future__ import annotations

from typing import Any


CACHED_SOURCE = "cached_common_question"

COMMON_QUESTION_CACHE = {
    "DEF warning meaning": {
        "keywords": ("def", "warning"),
        "answer": (
            "Meaning:\n"
            "DEF warning DEF level ya DEF system issue indicate kar sakti hai.\n"
            "Action:\n"
            "Vehicle ko safe jagah par rok kar DEF level/check message dekhein. Exact step manual se confirm karein.\n"
            "Safety:\n"
            "Warning ignore na karein, power derate ho sakta hai.\n"
            "Support:\n"
            "Agar warning clear nahi hoti, Eicher service support se contact karein."
        ),
    },
    "Engine oil change interval": {
        "keywords": ("engine", "oil", "change"),
        "answer": (
            "Meaning:\n"
            "Engine oil interval vehicle model aur duty cycle par depend karta hai.\n"
            "Action:\n"
            "Exact kilometre/hour interval ke liye available manual ya service schedule dekhein.\n"
            "Safety:\n"
            "Wrong interval engine wear badha sakta hai.\n"
            "Support:\n"
            "Authorized Eicher service center se interval confirm karein."
        ),
    },
    "Engine overheating": {
        "keywords": ("overheating",),
        "answer": (
            "Meaning:\n"
            "Engine overheating coolant, fan, radiator ya load condition se related ho sakta hai.\n"
            "Action:\n"
            "Safe jagah par ruk kar engine ko cool hone dein aur coolant level warning check karein.\n"
            "Safety:\n"
            "Garam engine par radiator cap turant na kholein.\n"
            "Support:\n"
            "Temperature normal na ho to Eicher service support se contact karein."
        ),
    },
    "Low coolant warning": {
        "keywords": ("coolant",),
        "answer": (
            "Meaning:\n"
            "Low coolant warning coolant level kam ya cooling system issue dikha sakti hai.\n"
            "Action:\n"
            "Safe stop ke baad coolant level check karein. Exact coolant type manual se confirm karein.\n"
            "Safety:\n"
            "Hot engine mein cap kholna dangerous ho sakta hai.\n"
            "Support:\n"
            "Leak ya repeated warning par Eicher service support se contact karein."
        ),
    },
    "Battery warning": {
        "keywords": ("battery", "warning"),
        "answer": (
            "Meaning:\n"
            "Battery warning charging system ya battery health issue indicate kar sakti hai.\n"
            "Action:\n"
            "Dashboard message, belt condition aur battery terminals visually check karein.\n"
            "Safety:\n"
            "Electrical issue ignore karne se vehicle stop ho sakta hai.\n"
            "Support:\n"
            "Authorized Eicher service support se diagnosis karayein."
        ),
    },
    "Brake pressure warning": {
        "keywords": ("brake", "pressure"),
        "answer": (
            "Meaning:\n"
            "Brake pressure warning braking system pressure low hone ka signal ho sakta hai.\n"
            "Action:\n"
            "Vehicle ko safe jagah par rok dein aur brake pressure build hone ka wait karein.\n"
            "Safety:\n"
            "Low brake pressure mein vehicle drive na karein.\n"
            "Support:\n"
            "Warning continue ho to Eicher service support se contact karein."
        ),
    },
    "Low pickup / low power": {
        "keywords": ("pickup",),
        "answer": (
            "Meaning:\n"
            "Low pickup/low power fuel, air, DEF, engine derate ya fault code se related ho sakta hai.\n"
            "Action:\n"
            "Dashboard warning aur fault message check karein. Exact cause manual/diagnosis se confirm hoga.\n"
            "Safety:\n"
            "Overtaking ya heavy load mein extra caution rakhein.\n"
            "Support:\n"
            "Issue repeat ho to Eicher service support se contact karein."
        ),
    },
    "Fuel filter warning": {
        "keywords": ("fuel", "filter"),
        "answer": (
            "Meaning:\n"
            "Fuel filter warning filter clogging ya water-in-fuel condition indicate kar sakti hai.\n"
            "Action:\n"
            "Dashboard instruction follow karein aur service schedule/manual se exact step confirm karein.\n"
            "Safety:\n"
            "Fuel system issue engine performance affect kar sakta hai.\n"
            "Support:\n"
            "Authorized Eicher service support se inspection karayein."
        ),
    },
    "Service interval": {
        "keywords": ("service", "interval"),
        "answer": (
            "Meaning:\n"
            "Service interval model, application aur operating condition par depend karta hai.\n"
            "Action:\n"
            "Exact interval ke liye vehicle manual/service schedule dekhein.\n"
            "Safety:\n"
            "Service delay reliability aur safety systems ko affect kar sakta hai.\n"
            "Support:\n"
            "Eicher service center se schedule confirm karein."
        ),
    },
    "Tyre pressure": {
        "keywords": ("tyre", "pressure"),
        "answer": (
            "Meaning:\n"
            "Tyre pressure load, tyre size aur model ke hisaab se vary karta hai.\n"
            "Action:\n"
            "Exact pressure vehicle placard/manual se confirm karein.\n"
            "Safety:\n"
            "Wrong pressure tyre wear, braking aur handling affect kar sakta hai.\n"
            "Support:\n"
            "Doubt ho to Eicher service support ya tyre specialist se check karayein."
        ),
    },
}


def get_cached_answer(normalized_query: str) -> dict[str, Any] | None:
    """Return a safe cached answer for common normalized driver questions."""
    query = normalized_query.lower()

    for question, entry in COMMON_QUESTION_CACHE.items():
        if all(keyword in query for keyword in entry["keywords"]):
            return {
                "matched_question": question,
                "answer_text": entry["answer"],
                "source": CACHED_SOURCE,
            }

    return None
