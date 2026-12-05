from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError
 
from backend.mock_db import MockAirlineDB
 
 
class LookupBookingArgs(BaseModel):
    pnr: Optional[str] = Field(default=None, description="6-character booking PNR, e.g. AI901X")
    last_name: Optional[str] = Field(default=None, description="Passenger last name if PNR is unknown")
    origin: Optional[str] = Field(default=None, description="3-letter departure airport code, e.g. DEL")
 
 
class SearchFlightsArgs(BaseModel):
    origin: str = Field(description="3-letter origin airport code")
    destination: str = Field(description="3-letter destination airport code")
    date: Optional[str] = Field(default=None, description="Travel date in YYYY-MM-DD format")
    time_window: Optional[str] = Field(default=None, description="morning, afternoon, or evening")
    fare_class: Optional[str] = Field(default=None, description="Economy Saver, Economy Flex, or Business")
    original_cabin: Optional[str] = Field(default=None, description="Passenger's original ticket cabin class")
 
 
class ConfirmRebookingArgs(BaseModel):
    pnr: str = Field(description="Verified cancelled booking PNR")
    new_flight_id: str = Field(description="Selected replacement flight ID, e.g. SL-412")
 
 
def get_tool_schemas() -> List[Dict[str, Any]]:
    """Return Session 4 JSON tool cards for documentation or LLM function calling."""
    return [
        {
            "name": "lookup_booking",
            "description": "Verify a passenger booking by PNR or last name against the mock airline DB.",
            "parameters": LookupBookingArgs.model_json_schema(),
        },
        {
            "name": "search_alternative_flights",
            "description": "Search open replacement flights on a route with Policy §4.1 fallback.",
            "parameters": SearchFlightsArgs.model_json_schema(),
        },
        {
            "name": "confirm_rebooking",
            "description": "Commit a confirmed rebooking and decrement seat inventory (confirmation required).",
            "parameters": ConfirmRebookingArgs.model_json_schema(),
        },
    ]
 
 
def build_backend_tools(db: MockAirlineDB) -> Dict[str, Callable[..., Dict[str, Any]]]:
    """Build Pydantic-validated tool callables injected into ReActRebookingAgent."""
 
    def lookup_booking(**kwargs: Any) -> Dict[str, Any]:
        try:
            args = LookupBookingArgs(**kwargs)
        except ValidationError as exc:
            return {"ok": False, "error": f"Invalid lookup arguments: {exc.errors()}"}
        return db.lookup_booking(pnr=args.pnr, last_name=args.last_name, origin=args.origin)
 
    def search_alternative_flights(**kwargs: Any) -> Dict[str, Any]:
        try:
            args = SearchFlightsArgs(**kwargs)
        except ValidationError as exc:
            return {"ok": False, "error": f"Invalid search arguments: {exc.errors()}"}
        return db.search_flights(
            origin=args.origin,
            destination=args.destination,
            date=args.date,
            time_window=args.time_window,
            fare_class=args.fare_class,
            original_cabin=args.original_cabin,
        )
 
    def confirm_rebooking(**kwargs: Any) -> Dict[str, Any]:
        try:
            args = ConfirmRebookingArgs(**kwargs)
        except ValidationError as exc:
            return {"ok": False, "error": f"Invalid confirmation arguments: {exc.errors()}"}
        return db.commit_rebooking(pnr=args.pnr, new_flight_id=args.new_flight_id)
 
    return {
        "lookup_booking": lookup_booking,
        "search_alternative_flights": search_alternative_flights,
        "confirm_rebooking": confirm_rebooking,
    }