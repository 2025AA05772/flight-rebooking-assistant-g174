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
git clone https://github.com/2025AA05772/flight-rebooking-assistant-g174.git
cd flight-rebooking-assistant-g174
```

Create and activate a virtual environment:

```cmd
:: Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional configuration:
- Copy `.env.example` to `.env` if you want to override defaults (`DB_PATH`, `API_BASE_URL`, `RRF_K`, `MAX_HISTORY_TURNS`, `MAX_REACT_STEPS`).
- Install `sentence-transformers` (`pip install sentence-transformers`) to enable dense `all-MiniLM-L6-v2` embeddings instead of the lightweight TF-IDF fallback.

## Running Locally

Open two terminals with `.venv` activated in both.

1. Start the FastAPI backend:
```bash
uvicorn app.api:app --reload
```

2. Start the Streamlit UI:
```bash
streamlit run app/ui.py
```


## Accessing the Application

**Local Setup**
- **Streamlit Chat UI:** `http://localhost:8501`
- **FastAPI Health Check:** `http://127.0.0.1:8000/health`
- **FastAPI Swagger UI (Interactive Docs & `/admin/

## Demo Prompts:
1. My flight was cancelled, PNR is AI901X, need evening Economy Flex
2. Actually make it tomorrow morning in Business instead
3. Is there a fee if I switch to business class ?
