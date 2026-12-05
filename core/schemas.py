from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

DialogueStage = Literal[
    "LOOKUP",
    "DISAMBIGUATE",
    "COLLECT_PREFS",
    "OFFER_OPTIONS",
    "AWAIT_CONFIRMATION",
    "COMPLETED",
]


class FlightOption(BaseModel):
    flight_id: str
    origin: str
    destination: str
    date: str
    departure_time: str
    time_window: str
    fare_class: str
    seats_available: int
    fare_difference_inr: int = 0
    stops: int = 0


class PolicyChunk(BaseModel):
    section_id: str
    title: str
    content: str
    rrf_score: float = 0.0


class ReActStep(BaseModel):
    """One Thought -> Action -> Observation step (Session 4 ReAct loop)."""
    step: int
    thought: str
    action: Optional[str] = None
    arguments: Dict[str, Any] = Field(default_factory=dict)
    observation: Optional[Dict[str, Any]] = None


class ScratchpadState(BaseModel):
    """RAISE-style Working Memory Scratchpad (Session 5) + Dependency Tracking."""
    session_id: str
    turn_count: int = 0
    stage: DialogueStage = "LOOKUP"

    # Verified booking fields (populated only from mock DB tool)
    pnr: Optional[str] = None
    passenger_name: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    original_flight_id: Optional[str] = None
    original_cabin: Optional[str] = None
    booking_status: Optional[str] = None
    candidate_bookings: List[Dict[str, Any]] = Field(default_factory=list)

    # Passenger preferences
    target_date: Optional[str] = None
    time_window: Optional[str] = None
    fare_class: Optional[str] = None

    # Dependent fields (auto-reset whenever preferences change)
    offered_flights: List[FlightOption] = Field(default_factory=list)
    selected_flight_id: Optional[str] = None
    awaiting_confirmation: bool = False
    confirmation_id: Optional[str] = None

    # Short-term memory (sliding window) & tool audit log
    history: List[Dict[str, str]] = Field(default_factory=list)
    tool_audit_log: List[Dict[str, Any]] = Field(default_factory=list)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    stage: DialogueStage
    scratchpad: Dict[str, Any]
    react_trace: List[ReActStep] = Field(default_factory=list)
    policy_citations: List[str] = Field(default_factory=list)