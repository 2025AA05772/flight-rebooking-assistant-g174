import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
 
SEED_PATH = Path("data/seed_flights.json")
DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "data/airline_mock.db"))
 
# Matches Policy §3.1 and Policy §3.2
UPGRADE_FARE_DIFF_INR = {
    ("Economy Saver", "Economy Flex"): 1200,
    ("Economy Flex", "Business"): 7500,
    ("Economy Saver", "Business"): 8500,
}
 
 
def compute_fare_difference(original_cabin: Optional[str], new_cabin: str) -> int:
    if not original_cabin or original_cabin == new_cabin:
        return 0
    return UPGRADE_FARE_DIFF_INR.get((original_cabin, new_cabin), 0)
 
 
class MockAirlineDB:
    """SQLite mock airline backend for bookings and alternative flight inventory."""
 
    def __init__(self, db_path: Path = DEFAULT_DB_PATH, seed_path: Path = SEED_PATH):
        self.db_path = Path(db_path)
        self.seed_path = Path(seed_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()
 
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
 
    def init_db(self, force_reseed: bool = False) -> None:
        with self._connect() as conn:
            if force_reseed:
                conn.execute("DROP TABLE IF EXISTS bookings")
                conn.execute("DROP TABLE IF EXISTS flights")
 
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bookings (
                    pnr TEXT PRIMARY KEY,
                    passenger_name TEXT NOT NULL,
                    last_name TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    destination TEXT NOT NULL,
                    flight_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    fare_class TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confirmation_id TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS flights (
                    flight_id TEXT PRIMARY KEY,
                    origin TEXT NOT NULL,
                    destination TEXT NOT NULL,
                    date TEXT NOT NULL,
                    departure_time TEXT NOT NULL,
                    time_window TEXT NOT NULL,
                    fare_class TEXT NOT NULL,
                    seats_available INTEGER NOT NULL,
                    stops INTEGER NOT NULL DEFAULT 0
                )
                """
            )
 
            existing = conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
            if existing == 0:
                seed = json.loads(self.seed_path.read_text(encoding="utf-8"))
                conn.executemany(
                    """
                    INSERT INTO bookings
                    (pnr, passenger_name, last_name, origin, destination, flight_id, date, fare_class, status)
                    VALUES (:pnr, :passenger_name, :last_name, :origin, :destination, :flight_id, :date, :fare_class, :status)
                    """,
                    seed["bookings"],
                )
                conn.executemany(
                    """
                    INSERT INTO flights
                    (flight_id, origin, destination, date, departure_time, time_window, fare_class, seats_available, stops)
                    VALUES (:flight_id, :origin, :destination, :date, :departure_time, :time_window, :fare_class, :seats_available, :stops)
                    """,
                    seed["flights"],
                )
 
    def lookup_booking(
        self,
        pnr: Optional[str] = None,
        last_name: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            if pnr:
                row = conn.execute(
                    "SELECT * FROM bookings WHERE UPPER(pnr) = UPPER(?)", (pnr,)
                ).fetchone()
                if not row:
                    return {"ok": False, "error": f"No booking found for PNR '{pnr}'."}
                return {"ok": True, "booking": dict(row)}
 
            if last_name:
                query = "SELECT * FROM bookings WHERE LOWER(last_name) = LOWER(?)"
                params: List[Any] = [last_name]
                if origin:
                    query += " AND UPPER(origin) = UPPER(?)"
                    params.append(origin)
                rows = [dict(r) for r in conn.execute(query, params).fetchall()]
                if not rows:
                    return {"ok": False, "error": f"No booking found for last name '{last_name}'."}
                if len(rows) > 1:
                    return {"ok": True, "ambiguous": True, "matches": rows}
                return {"ok": True, "booking": rows[0]}
 
        return {"ok": False, "error": "Please provide a PNR or passenger last name."}
 
    def search_flights(
        self,
        origin: str,
        destination: str,
        date: Optional[str] = None,
        time_window: Optional[str] = None,
        fare_class: Optional[str] = None,
        original_cabin: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            query = "SELECT * FROM flights WHERE UPPER(origin)=UPPER(?) AND UPPER(destination)=UPPER(?) AND seats_available > 0"
            params: List[Any] = [origin, destination]
            if date:
                query += " AND date = ?"
                params.append(date)
            if time_window:
                query += " AND LOWER(time_window) = LOWER(?)"
                params.append(time_window)
            if fare_class:
                query += " AND LOWER(fare_class) = LOWER(?)"
                params.append(fare_class)
            query += " ORDER BY date ASC, departure_time ASC"
 
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
            note = "Here are the available rebooking options:"
 
            # Policy §4.1 fallback: if requested window/date is sold out, suggest nearest open flights
            if not rows:
                fallback_rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT * FROM flights
                        WHERE UPPER(origin)=UPPER(?) AND UPPER(destination)=UPPER(?) AND seats_available > 0
                        ORDER BY date ASC, departure_time ASC
                        LIMIT 3
                        """,
                        (origin, destination),
                    ).fetchall()
                ]
                if not fallback_rows:
                    return {"ok": False, "flights": [], "error": "No open seats found on this route."}
                rows = fallback_rows
                note = (
                    "No seats remain in your requested time window/cabin. "
                    "Per Policy §4.1, here are the nearest available flights on this route:"
                )
 
            for r in rows:
                r["fare_difference_inr"] = compute_fare_difference(original_cabin, r["fare_class"])
 
            return {"ok": True, "flights": rows, "note": note}
 
    def commit_rebooking(self, pnr: str, new_flight_id: str) -> Dict[str, Any]:
        with self._connect() as conn:
            booking = conn.execute(
                "SELECT * FROM bookings WHERE UPPER(pnr) = UPPER(?)", (pnr,)
            ).fetchone()
            if not booking:
                return {"ok": False, "error": f"Booking '{pnr}' not found."}
            if booking["status"] != "CANCELLED":
                return {"ok": False, "error": f"Booking '{pnr}' has status '{booking['status']}' and cannot be rebooked."}
 
            flight = conn.execute(
                "SELECT * FROM flights WHERE UPPER(flight_id) = UPPER(?)", (new_flight_id,)
            ).fetchone()
            if not flight:
                return {"ok": False, "error": f"Flight '{new_flight_id}' not found."}
            if flight["seats_available"] <= 0:
                return {"ok": False, "error": f"Flight '{new_flight_id}' has no seats remaining."}
 
            conf_id = f"CONF-{booking['pnr']}-{flight['flight_id'].replace('-', '')}"
            conn.execute(
                "UPDATE flights SET seats_available = seats_available - 1 WHERE flight_id = ?",
                (flight["flight_id"],),
            )
            conn.execute(
                "UPDATE bookings SET flight_id = ?, fare_class = ?, status = 'REBOOKED', confirmation_id = ? WHERE pnr = ?",
                (flight["flight_id"], flight["fare_class"], conf_id, booking["pnr"]),
            )
            return {
                "ok": True,
                "pnr": booking["pnr"],
                "new_flight_id": flight["flight_id"],
                "confirmation_id": conf_id,
                "fare_difference_inr": compute_fare_difference(booking["fare_class"], flight["fare_class"]),
            }