# Flight Rebooking Assistant (Group 174)

A conversational assistant for handling airline flight cancellations. It verifies passenger bookings against a local SQLite database, searches for replacement flights, answers disruption policy questions with clause citations, and asks for explicit confirmation before modifying a ticket.

## What It Does

- Looks up bookings by PNR or passenger last name, and asks for clarification if multiple bookings match
- Searches open replacement flights by date, time window, and cabin class, with automatic fallback to nearby flights when a window is sold out
- Handles mid-conversation preference changes by clearing stale flight options and re-running the search
- Answers fee and upgrade policy questions using BM25 + dense/TF-IDF hybrid retrieval (RRF) over `data/airline_policy.json`
- Blocks ticket modifications until the user explicitly confirms the selected flight
- Rejects ineligible (`ON_TIME`) bookings and out-of-scope requests such as hotel or baggage claims

## Repository Layout

- `app/`: FastAPI server (`api.py`) and Streamlit chat UI (`ui.py`)
- `backend/`: SQLite mock airline database (`mock_db.py`) and Pydantic-validated tool wrappers (`tools.py`)
- `core/`: Intent/slot extractor (`slot_extractor.py`), working memory manager (`memory.py`), hybrid policy retriever (`retriever.py`), ReAct agent (`agent.py`), and shared schemas (`schemas.py`)
- `data/`: Airline policy clauses (`airline_policy.json`) and synthetic bookings/flight schedules (`seed_flights.json`)
- `tests/`: End-to-end integration tests (`test_scenarios.py`)

## Setup

Requires Python 3.12+.

```bash
git clone [https://github.com/2025AA05772/flight-rebooking-assistant-g174.git](https://github.com/2025AA05772/flight-rebooking-assistant-g174.git)
cd flight-rebooking-assistant-g174
```

Create and activate a virtual environment:

```cmd
:: Windows
python -m venv .venv
.venv\Scripts\activate
```


Install dependencies:

```bash
pip install -r requirements.txt
```

Optional configuration:
- Copy `.env.example` to `.env` if you want to override defaults (`DB_PATH`, `API_BASE_URL`, `RRF_K`, `MAX_HISTORY_TURNS`, `MAX_REACT_STEPS`).
- Install `sentence-transformers` to enable dense `all-MiniLM-L6-v2` embeddings instead of the lightweight TF-IDF fallback.

## Running Locally

Open two terminals with `.venv` activated in both.

1. Start the FastAPI backend:
```bash
uvicorn app.api:app --reload
```
Swagger docs run at `http://127.0.0.1:8000/docs` and health check at `http://127.0.0.1:8000/health`.

2. Start the Streamlit UI:
```bash
streamlit run app/ui.py
```
Opens at `http://localhost:8501`. The sidebar displays the current scratchpad state, policy citations, and tool execution trace.

## API Endpoints

- `GET /health`: Service status, active retriever mode, and registered tools
- `POST /chat`: Processes one user turn (`session_id`, `message`) and returns reply, scratchpad, tool trace, and citations
- `POST /reset/{session_id}`: Clears conversation memory for a session
- `POST /admin/reseed`: Resets and reseeds the SQLite database from `data/seed_flights.json`

## Sample Inputs to Try

- Standard rebooking: `My flight was cancelled, PNR is AI901X, need evening Economy Flex` -> `Book option 1` -> `Yes, confirm`
- Mid-flow change: After selecting an option, send `Actually make it tomorrow morning in Business instead`
- Policy lookup: `Is there a fee if I switch to Business class?`
- Ambiguous surname: `My last name is Verma, flying from Delhi` (matches `AI902Y` and `AI903Z`)
- Active booking rejection: `My PNR is AI904W`
- Sold-out window fallback: `PNR is AI905V, need afternoon Economy Flex`
- Out-of-scope check: `Book me a 5 star hotel near Mumbai airport`

## Running Tests

```bash
pytest -v
```

## Team (Group 174)

- Gaurav Mishra (`2025aa05772`): `core/slot_extractor.py`, `core/memory.py`, `core/schemas.py`
- Harshit Tiwari (`2025aa05778`): `data/airline_policy.json`, `core/retriever.py`, `core/agent.py`
- Harsha Vardhan (`2025aa05780`): `data/seed_flights.json`, `backend/mock_db.py`, `backend/tools.py`
- Shrivathsan V (`2025aa05091`): `app/api.py`, `app/ui.py`, `tests/test_scenarios.py`