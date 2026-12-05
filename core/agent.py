import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.retriever import HybridPolicyRetriever
from core.schemas import FlightOption, ReActStep, ScratchpadState

MAX_REACT_STEPS = int(os.getenv("MAX_REACT_STEPS", "6"))
ALLOWED_TOOLS = {
    "lookup_booking",
    "search_alternative_flights",
    "confirm_rebooking",
    "lookup_policy",
}
CONFIRMATION_REQUIRED_TOOLS = {"confirm_rebooking"}


class ReActRebookingAgent:
    """
    Session 4 ReAct Tool-Calling Agent with Session 6 Hybrid RAG:
    - Enforces tool allow-list, max_steps cap, repetition guard, and confirmation gate
    - Accepts backend tools via dependency injection for modular testing
    """

    def __init__(
        self,
        retriever: HybridPolicyRetriever,
        tools: Optional[Dict[str, Callable[..., Dict[str, Any]]]] = None,
        max_steps: int = MAX_REACT_STEPS,
    ):
        self.retriever = retriever
        self.tools: Dict[str, Callable[..., Dict[str, Any]]] = dict(tools or {})
        self.tools["lookup_policy"] = self._tool_lookup_policy
        self.max_steps = max_steps

    def _tool_lookup_policy(self, query: str) -> Dict[str, Any]:
        return self.retriever.answer_policy_question(query)

    def execute_tool(
        self,
        state: ScratchpadState,
        trace: List[ReActStep],
        called_signatures: set,
        thought: str,
        tool_name: str,
        arguments: Dict[str, Any],
        explicit_confirm: bool = False,
    ) -> Tuple[Dict[str, Any], bool]:
        """Guarded tool execution: allow-list, max_steps, repetition, and confirmation gate."""
        step_num = len(trace) + 1

        if step_num > self.max_steps:
            obs = {"ok": False, "error": f"Exceeded max_steps ({self.max_steps})."}
            trace.append(ReActStep(step=step_num, thought=thought, action=tool_name, arguments=arguments, observation=obs))
            return obs, False

        if tool_name not in ALLOWED_TOOLS or tool_name not in self.tools:
            obs = {"ok": False, "error": f"Tool '{tool_name}' is not permitted or not registered."}
            trace.append(ReActStep(step=step_num, thought=thought, action=tool_name, arguments=arguments, observation=obs))
            return obs, False

        sig = (tool_name, tuple(sorted((k, str(v)) for k, v in arguments.items())))
        if sig in called_signatures:
            obs = {"ok": False, "error": "Repetition guard blocked duplicate tool call in same turn."}
            trace.append(ReActStep(step=step_num, thought=thought, action=tool_name, arguments=arguments, observation=obs))
            return obs, False

        if tool_name in CONFIRMATION_REQUIRED_TOOLS and not explicit_confirm:
            obs = {
                "ok": False,
                "needs_confirmation": True,
                "error": "Explicit user confirmation required before committing rebooking.",
            }
            trace.append(ReActStep(step=step_num, thought=thought, action=tool_name, arguments=arguments, observation=obs))
            return obs, False

        called_signatures.add(sig)
        try:
            obs = self.tools[tool_name](**arguments)
        except Exception as exc:
            obs = {"ok": False, "error": f"Tool execution error: {exc}"}

        trace.append(
            ReActStep(
                step=step_num,
                thought=thought,
                action=tool_name,
                arguments=arguments,
                observation=obs,
            )
        )
        state.tool_audit_log.append(
            {"turn": state.turn_count, "tool": tool_name, "arguments": arguments, "ok": obs.get("ok", True)}
        )
        return obs, bool(obs.get("ok", True))

    def _quick_parse(self, message: str) -> Dict[str, Any]:
        """Lightweight fallback parser when running standalone before Member 1 merge."""
        lower = message.lower().strip()
        pnr_match = re.search(r"\b([A-Z]{2}\d{3,4}[A-Z]{0,3})\b", message, re.IGNORECASE)
        flight_match = re.search(r"\b(SL-\d{3})\b", message, re.IGNORECASE)
        opt_match = re.search(r"\b(?:option|number|#)\s*([1-9])\b", lower)
        is_policy = bool(re.search(r"\b(fee|policy|waived|charge|upgrade|fare difference)\b", lower))
        is_oos = bool(re.search(r"\b(hotel|baggage|luggage|weather|cab|taxi|joke)\b", lower))
        is_confirm = bool(re.search(r"^(yes|yep|confirm|confirmed|go ahead|proceed)\b", lower))
        is_deny = bool(re.search(r"^(no|cancel|stop|wait)\b", lower))
        return {
            "pnr": pnr_match.group(1).upper() if pnr_match else None,
            "selected_flight_id": flight_match.group(1).upper() if flight_match else None,
            "option_index": int(opt_match.group(1)) if opt_match else None,
            "intent": (
                "out_of_scope" if is_oos
                else "ask_policy" if is_policy
                else "confirm_action" if is_confirm
                else "deny_or_cancel" if is_deny
                else "select_flight" if (flight_match or opt_match)
                else "rebook_flight"
            ),
        }

    def run_turn(
        self,
        state: ScratchpadState,
        user_message: str,
        parsed_turn: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, List[ReActStep], List[str]]:
        """Execute one ReAct reasoning turn and return (reply, react_trace, citations)."""
        trace: List[ReActStep] = []
        citations: List[str] = []
        called_sigs: set = set()
        parsed = parsed_turn or self._quick_parse(user_message)
        intent = parsed.get("intent", "rebook_flight")

        # 1. Out-of-scope guardrail grounded in Policy §6.1
        if intent == "out_of_scope":
            obs, _ = self.execute_tool(
                state, trace, called_sigs,
                thought="User request appears outside flight rebooking scope; verify scope policy.",
                tool_name="lookup_policy",
                arguments={"query": "scope of automated rebooking assistant hotel baggage"},
            )
            citations.extend(obs.get("citations", []))
            return (
                f"I can only assist with cancelled flight rebooking and disruption policies. {obs.get('answer', '')}",
                trace,
                citations,
            )

        # 2. Policy question (Session 6 Hybrid RAG)
        if intent == "ask_policy":
            obs, _ = self.execute_tool(
                state, trace, called_sigs,
                thought="User asked a policy question; retrieve grounded clauses via Hybrid BM25+RRF.",
                tool_name="lookup_policy",
                arguments={"query": user_message},
            )
            citations.extend(obs.get("citations", []))
            return obs.get("answer", "Please check airline disruption policy."), trace, citations

        # 3. Confirmation gate: finalize only after explicit approval in AWAIT_CONFIRMATION
        if state.awaiting_confirmation and state.selected_flight_id:
            if intent == "confirm_action":
                obs, ok = self.execute_tool(
                    state, trace, called_sigs,
                    thought="User explicitly confirmed selection; commit rebooking via tool.",
                    tool_name="confirm_rebooking",
                    arguments={"pnr": state.pnr, "new_flight_id": state.selected_flight_id},
                    explicit_confirm=True,
                )
                if ok:
                    state.confirmation_id = obs.get("confirmation_id")
                    state.awaiting_confirmation = False
                    state.stage = "COMPLETED"
                    return (
                        f"Rebooking confirmed! New flight: {state.selected_flight_id} for PNR {state.pnr}. "
                        f"Confirmation ID: {state.confirmation_id}.",
                        trace,
                        citations,
                    )
                return f"Could not finalize rebooking: {obs.get('error', 'unknown error')}.", trace, citations

            if intent == "deny_or_cancel":
                state.selected_flight_id = None
                state.awaiting_confirmation = False
                state.stage = "OFFER_OPTIONS" if state.offered_flights else "COLLECT_PREFS"
                trace.append(ReActStep(step=1, thought="User declined confirmation; keep booking unchanged."))
                return "No problem—I have not changed your ticket. Tell me another flight option or preference.", trace, citations

        # 4. Lookup booking if PNR/last_name provided and booking not yet verified
        pnr = parsed.get("pnr")
        last_name = parsed.get("last_name")
        if (pnr or last_name) and (not state.pnr or (pnr and pnr != state.pnr)):
            lookup_args = {"pnr": pnr, "last_name": last_name, "origin": parsed.get("origin")}
            obs, ok = self.execute_tool(
                state, trace, called_sigs,
                thought="Verify booking details against mock airline database.",
                tool_name="lookup_booking",
                arguments={k: v for k, v in lookup_args.items() if v is not None},
            )
            if not ok:
                return f"I could not verify that booking: {obs.get('error', 'not found')}. Please check your PNR.", trace, citations
            if obs.get("ambiguous"):
                state.candidate_bookings = obs.get("matches", [])
                state.stage = "DISAMBIGUATE"
                listing = "; ".join(
                    f"{m['pnr']} ({m['origin']}->{m['destination']}, {m['flight_id']})"
                    for m in state.candidate_bookings
                )
                return f"I found multiple cancelled bookings under that name: {listing}. Which PNR would you like to rebook? [Policy §5.1]", trace, ["Policy §5.1"]
            booking = obs["booking"]
            if booking.get("status") != "CANCELLED":
                return (
                    f"Booking {booking['pnr']} ({booking['flight_id']}) is currently {booking['status']}, "
                    "not CANCELLED. Only cancelled flights qualify for free disruption rebooking. [Policy §1.1]",
                    trace,
                    ["Policy §1.1"],
                )
            state.pnr = booking["pnr"]
            state.passenger_name = booking["passenger_name"]
            state.origin = booking["origin"]
            state.destination = booking["destination"]
            state.original_flight_id = booking["flight_id"]
            state.original_cabin = booking["fare_class"]
            state.booking_status = booking["status"]
            state.target_date = parsed.get("target_date") or state.target_date or booking.get("date")
            state.stage = "COLLECT_PREFS"

        # 5. Select flight from currently offered options -> enter AWAIT_CONFIRMATION
        if state.offered_flights and intent == "select_flight":
            chosen: Optional[FlightOption] = None
            if parsed.get("selected_flight_id"):
                chosen = next(
                    (f for f in state.offered_flights if f.flight_id.upper() == parsed["selected_flight_id"].upper()),
                    None,
                )
            elif parsed.get("option_index"):
                idx = parsed["option_index"] - 1
                if 0 <= idx < len(state.offered_flights):
                    chosen = state.offered_flights[idx]
            if chosen:
                state.selected_flight_id = chosen.flight_id
                state.awaiting_confirmation = True
                state.stage = "AWAIT_CONFIRMATION"
                trace.append(ReActStep(step=len(trace) + 1, thought="Flight chosen; pause for explicit confirmation gate."))
                return (
                    f"Please confirm rebooking PNR {state.pnr} onto {chosen.flight_id} "
                    f"({chosen.origin}->{chosen.destination}, {chosen.date} {chosen.departure_time}, "
                    f"{chosen.fare_class}, fare difference INR {chosen.fare_difference_inr}). Reply 'Yes' to confirm.",
                    trace,
                    citations,
                )

        # 6. Search flights once booking is verified
        if state.pnr and "search_alternative_flights" in self.tools:
            search_args = {
                "origin": state.origin,
                "destination": state.destination,
                "date": parsed.get("target_date") or state.target_date,
                "time_window": parsed.get("time_window") or state.time_window,
                "fare_class": parsed.get("fare_class") or state.fare_class or state.original_cabin,
                "original_cabin": state.original_cabin,
            }
            obs, ok = self.execute_tool(
                state, trace, called_sigs,
                thought="Search available alternative flights matching verified route and preferences.",
                tool_name="search_alternative_flights",
                arguments={k: v for k, v in search_args.items() if v is not None},
            )
            if ok and obs.get("flights"):
                state.offered_flights = [FlightOption(**f) for f in obs["flights"]]
                state.stage = "OFFER_OPTIONS"
                lines = [
                    f"{i}. {f.flight_id} | {f.date} {f.departure_time} ({f.time_window}) | {f.fare_class} | Fare diff: INR {f.fare_difference_inr} | Seats: {f.seats_available}"
                    for i, f in enumerate(state.offered_flights, start=1)
                ]
                prefix = obs.get("note", "Here are the available rebooking options:")
                return prefix + "\n" + "\n".join(lines) + "\nWhich option would you like to select?", trace, citations

        if not state.pnr:
            trace.append(ReActStep(step=len(trace) + 1, thought="Booking not yet identified; ask for PNR or last name."))
            return "Please share your 6-character PNR (or your last name and departure city) so I can look up your cancelled flight.", trace, citations

        return (
            f"Verified cancelled booking {state.pnr} ({state.origin}->{state.destination}). "
            "What date, time window (morning/afternoon/evening), and cabin class would you prefer?",
            trace,
            citations,
        )