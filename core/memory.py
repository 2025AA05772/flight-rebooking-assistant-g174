import os
from typing import Any, Dict, List, Optional
 
from core.schemas import FlightOption, ScratchpadState
 
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
 
 
class WorkingMemoryManager:
    """
    Session 5 Hybrid Memory Manager:
    - Short-term working memory: sliding-window trimmed dialogue history
    - RAISE-style Scratchpad: structured state with contradiction/dependency reset
    """
 
    def __init__(self, max_history_turns: int = MAX_HISTORY_TURNS):
        self.max_history_turns = max_history_turns
        self._sessions: Dict[str, ScratchpadState] = {}
 
    def get_or_create(self, session_id: str) -> ScratchpadState:
        if session_id not in self._sessions:
            self._sessions[session_id] = ScratchpadState(session_id=session_id)
        return self._sessions[session_id]
 
    def reset_session(self, session_id: str) -> ScratchpadState:
        self._sessions[session_id] = ScratchpadState(session_id=session_id)
        return self._sessions[session_id]
 
    def append_turn(self, state: ScratchpadState, role: str, content: str) -> None:
        """Append message and trim short-term history to the latest N turns."""
        state.history.append({"role": role, "content": content})
        if role == "user":
            state.turn_count += 1
        max_messages = self.max_history_turns * 2
        if len(state.history) > max_messages:
            state.history = state.history[-max_messages:]
 
    def apply_verified_booking(self, state: ScratchpadState, booking: Dict[str, Any]) -> None:
        """Store verified booking facts returned by the mock airline DB tool."""
        state.pnr = booking["pnr"]
        state.passenger_name = booking["passenger_name"]
        state.origin = booking["origin"]
        state.destination = booking["destination"]
        state.original_flight_id = booking["flight_id"]
        state.original_cabin = booking["fare_class"]
        state.booking_status = booking["status"]
        state.candidate_bookings = []
        if not state.target_date:
            state.target_date = booking.get("date")
        if state.stage in ("LOOKUP", "DISAMBIGUATE"):
            state.stage = "COLLECT_PREFS"
 
    def update_preferences(
        self,
        state: ScratchpadState,
        target_date: Optional[str] = None,
        time_window: Optional[str] = None,
        fare_class: Optional[str] = None,
    ) -> List[str]:
        """
        RAISE-style contradiction handling:
        If any preference changes after flights were offered or selected,
        invalidate stale flight options and confirmation state immediately.
        """
        changed_fields: List[str] = []
 
        if target_date and target_date != state.target_date:
            state.target_date = target_date
            changed_fields.append("target_date")
 
        if time_window and time_window != state.time_window:
            state.time_window = time_window
            changed_fields.append("time_window")
 
        if fare_class and fare_class != state.fare_class:
            state.fare_class = fare_class
            changed_fields.append("fare_class")
 
        if changed_fields and (state.offered_flights or state.selected_flight_id or state.awaiting_confirmation):
            state.offered_flights = []
            state.selected_flight_id = None
            state.awaiting_confirmation = False
            if state.pnr:
                state.stage = "COLLECT_PREFS"
            state.tool_audit_log.append({
                "event": "dependency_reset",
                "changed_fields": changed_fields,
                "reason": "Cleared stale flight options/selection due to preference update",
            })
 
        return changed_fields
 
    def set_offered_flights(self, state: ScratchpadState, flights: List[FlightOption]) -> None:
        state.offered_flights = flights
        state.selected_flight_id = None
        state.awaiting_confirmation = False
        if flights:
            state.stage = "OFFER_OPTIONS"
 
    def select_flight(self, state: ScratchpadState, flight_id: str) -> Optional[FlightOption]:
        for option in state.offered_flights:
            if option.flight_id.upper() == flight_id.upper():
                state.selected_flight_id = option.flight_id
                state.awaiting_confirmation = True
                state.stage = "AWAIT_CONFIRMATION"
                return option
        return None
 
    def mark_completed(self, state: ScratchpadState, confirmation_id: str) -> None:
        state.confirmation_id = confirmation_id
        state.awaiting_confirmation = False
        state.stage = "COMPLETED"
 
    def render_scratchpad_text(self, state: ScratchpadState) -> str:
        """Format the current scratchpad cleanly for LLM prompts or UI inspection."""
        offered = ", ".join(
            f"{f.flight_id} ({f.departure_time} {f.fare_class}, +INR {f.fare_difference_inr})"
            for f in state.offered_flights
        ) or "None"
        return (
            f"Stage: {state.stage} | Turn: {state.turn_count}\n"
            f"Booking: PNR={state.pnr} | Passenger={state.passenger_name} | "
            f"Route={state.origin}->{state.destination} | Status={state.booking_status}\n"
            f"Preferences: Date={state.target_date} | Window={state.time_window} | Cabin={state.fare_class}\n"
            f"Offered Flights: {offered}\n"
            f"Selected Flight: {state.selected_flight_id} | Awaiting Confirmation: {state.awaiting_confirmation}"
        )