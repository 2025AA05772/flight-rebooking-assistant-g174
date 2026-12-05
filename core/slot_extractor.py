import re
from typing import Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

IntentType = Literal[
    "rebook_flight",
    "change_preference",
    "select_flight",
    "confirm_action",
    "deny_or_cancel",
    "ask_policy",
    "out_of_scope",
]

CITY_TO_CODE = {
    "delhi": "DEL", "del": "DEL",
    "bangalore": "BLR", "bengaluru": "BLR", "blr": "BLR",
    "mumbai": "BOM", "bom": "BOM",
    "hyderabad": "HYD", "hyd": "HYD",
    "chennai": "MAA", "maa": "MAA",
}

ORDINAL_TO_INDEX = {
    "1st": 1, "first": 1, "one": 1,
    "2nd": 2, "second": 2, "two": 2,
    "3rd": 3, "third": 3, "three": 3,
}

INTENT_TRAINING_SAMPLES = [
    ("my flight got cancelled help me rebook", "rebook_flight"),
    ("pnr is ai901x need an evening economy flex flight", "rebook_flight"),
    ("i forgot my pnr my last name is sharma flying from delhi", "rebook_flight"),
    ("please find alternative flights for ai902y", "rebook_flight"),
    ("rebook my cancelled ticket from delhi to bangalore", "rebook_flight"),
    ("actually make it tomorrow morning in business class instead", "change_preference"),
    ("change my preference to evening flights", "change_preference"),
    ("switch to business class instead", "change_preference"),
    ("never mind make it tomorrow afternoon", "change_preference"),
    ("instead of evening show me morning options", "change_preference"),
    ("book option 1 please", "select_flight"),
    ("i will take the second option", "select_flight"),
    ("select flight sl-412", "select_flight"),
    ("go with sl-420", "select_flight"),
    ("choose option 2", "select_flight"),
    ("yes confirm my rebooking", "confirm_action"),
    ("yes go ahead and book it", "confirm_action"),
    ("confirmed please finalize the ticket", "confirm_action"),
    ("yes please proceed", "confirm_action"),
    ("no do not confirm yet", "deny_or_cancel"),
    ("cancel that wait", "deny_or_cancel"),
    ("no stop i changed my mind", "deny_or_cancel"),
    ("is there a fee if i switch to business class", "ask_policy"),
    ("what is the rebooking fee for cancelled flights", "ask_policy"),
    ("do i have to pay fare difference for same cabin", "ask_policy"),
    ("tell me the cancellation and upgrade policy", "ask_policy"),
    ("book me a 5 star hotel near mumbai airport", "out_of_scope"),
    ("i want to file a lost baggage claim", "out_of_scope"),
    ("what is the weather in bangalore today", "out_of_scope"),
    ("book a cab from delhi airport", "out_of_scope"),
]


class ExtractedTurn(BaseModel):
    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    pnr: Optional[str] = None
    last_name: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    target_date: Optional[str] = None
    time_window: Optional[str] = None
    fare_class: Optional[str] = None
    selected_flight_id: Optional[str] = None
    option_index: Optional[int] = None


class SlotExtractor:
    """Hybrid NLU: TF-IDF intent classifier + deterministic slot & safety rules."""

    def __init__(self):
        texts = [t for t, _ in INTENT_TRAINING_SAMPLES]
        labels = [y for _, y in INTENT_TRAINING_SAMPLES]
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, C=3.0, random_state=42)),
        ])
        self.model.fit(texts, labels)

    def _predict_intent(self, text: str) -> Tuple[str, float]:
        probs = self.model.predict_proba([text])[0]
        idx = int(probs.argmax())
        return str(self.model.classes_[idx]), round(float(probs[idx]), 3)

    def extract_slots(self, text: str) -> Dict[str, Optional[object]]:
        lower = text.lower()
        slots: Dict[str, Optional[object]] = {}

        # Flight ID (e.g., SL-412)
        flight_match = re.search(r"\b(SL-\d{3})\b", text, re.IGNORECASE)
        if flight_match:
            slots["selected_flight_id"] = flight_match.group(1).upper()

        # PNR (e.g., AI901X, AI906ERR, ZZ9999)
        pnr_match = re.search(r"\b([A-Z]{2}\d{3,4}[A-Z]{0,3})\b", text, re.IGNORECASE)
        if pnr_match:
            slots["pnr"] = pnr_match.group(1).upper()

        # Last name lookup when passenger forgets PNR
        name_match = re.search(
            r"(?:last name|surname|name)\s*(?:is|:)?\s*([a-zA-Z]+)", text, re.IGNORECASE
        )
        if name_match:
            slots["last_name"] = name_match.group(1).capitalize()

        # Origin & Destination cities
        from_match = re.search(r"\bfrom\s+([a-zA-Z]+)\b", lower)
        if from_match and from_match.group(1) in CITY_TO_CODE:
            slots["origin"] = CITY_TO_CODE[from_match.group(1)]

        to_match = re.search(r"\bto\s+([a-zA-Z]+)\b", lower)
        if to_match and to_match.group(1) in CITY_TO_CODE:
            slots["destination"] = CITY_TO_CODE[to_match.group(1)]

        # Date (explicit or relative to synthetic schedule date 2026-12-06)
        date_match = re.search(r"\b(2026-12-\d{2})\b", text)
        if date_match:
            slots["target_date"] = date_match.group(1)
        elif "tomorrow" in lower or "next day" in lower:
            slots["target_date"] = "2026-12-07"
        elif "today" in lower:
            slots["target_date"] = "2026-12-06"

        # Time window
        for window in ("morning", "afternoon", "evening"):
            if window in lower:
                slots["time_window"] = window
                break

        # Cabin / fare class
        if "economy saver" in lower or "saver" in lower:
            slots["fare_class"] = "Economy Saver"
        elif "economy flex" in lower or "flex" in lower:
            slots["fare_class"] = "Economy Flex"
        elif "business" in lower:
            slots["fare_class"] = "Business"

        # Option index ("option 1", "second option")
        opt_match = re.search(r"\b(?:option|number|#)\s*([1-9])\b", lower)
        if opt_match:
            slots["option_index"] = int(opt_match.group(1))
        else:
            for word, idx in ORDINAL_TO_INDEX.items():
                if re.search(rf"\b{word}\b", lower):
                    slots["option_index"] = idx
                    break

        return slots

    def parse(self, text: str) -> ExtractedTurn:
        lower = text.lower().strip()
        intent, confidence = self._predict_intent(text)
        slots = self.extract_slots(text)

        # Deterministic safety overrides for high-stakes turns
        if re.search(r"\b(hotel|baggage|luggage|weather|cab|taxi|joke)\b", lower):
            intent, confidence = "out_of_scope", max(confidence, 0.90)
        elif re.search(r"\b(fee|policy|waived|charge|fare difference|upgrade cost|rules)\b", lower):
            intent, confidence = "ask_policy", max(confidence, 0.85)
        elif re.search(r"\b(no|cancel|stop|don't|do not|wait)\b", lower) and not slots:
            intent, confidence = "deny_or_cancel", max(confidence, 0.85)
        elif re.search(r"^(yes|yep|confirm|confirmed|go ahead|proceed|book it)\b", lower):
            intent, confidence = "confirm_action", max(confidence, 0.90)
        elif slots.get("selected_flight_id") or slots.get("option_index"):
            intent, confidence = "select_flight", max(confidence, 0.88)
        elif re.search(r"\b(actually|instead|change|switch|never mind)\b", lower) and any(
            k in slots for k in ("target_date", "time_window", "fare_class")
        ):
            intent, confidence = "change_preference", max(confidence, 0.85)
        elif confidence < 0.25 and not slots:
            intent = "out_of_scope"

        return ExtractedTurn(intent=intent, confidence=confidence, **slots)