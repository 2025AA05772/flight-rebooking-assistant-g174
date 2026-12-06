import pytest
from fastapi.testclient import TestClient
 
from app.api import app
 
client = TestClient(app)
 
 
@pytest.fixture(autouse=True)
def reset_state():
    """Reseed the SQLite mock DB before every test for deterministic results."""
    resp = client.post("/admin/reseed")
    assert resp.status_code == 200
 
 
def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "lookup_policy" in body["registered_tools"]
 
 
def test_happy_path_rebooking_with_confirmation_gate():
    sid = "test-happy-path"
    client.post(f"/reset/{sid}")
 
    # Turn 1: Verify cancelled PNR + search flights
    r1 = client.post("/chat", json={"session_id": sid, "message": "My flight was cancelled, PNR is AI901X, need evening Economy Flex"}).json()
    assert r1["scratchpad"]["stage"] == "OFFER_OPTIONS"
    assert len(r1["scratchpad"]["offered_flights"]) == 2
 
    # Turn 2: Select option 1 -> must pause at confirmation gate
    r2 = client.post("/chat", json={"session_id": sid, "message": "Book option 1"}).json()
    assert r2["scratchpad"]["stage"] == "AWAIT_CONFIRMATION"
    assert r2["scratchpad"]["awaiting_confirmation"] is True
    assert r2["scratchpad"]["selected_flight_id"] == "SL-412"
    assert r2["scratchpad"]["confirmation_id"] is None
 
    # Turn 3: Explicit confirmation -> commits rebooking
    r3 = client.post("/chat", json={"session_id": sid, "message": "Yes, confirm"}).json()
    assert r3["scratchpad"]["stage"] == "COMPLETED"
    assert r3["scratchpad"]["confirmation_id"] == "CONF-AI901X-SL412"
 
 
def test_preference_change_triggers_raise_scratchpad_reset():
    sid = "test-pref-change"
    client.post(f"/reset/{sid}")
 
    client.post("/chat", json={"session_id": sid, "message": "PNR is AI901X, evening Economy Flex"})
    r2 = client.post("/chat", json={"session_id": sid, "message": "Book option 1"}).json()
    assert r2["scratchpad"]["selected_flight_id"] == "SL-412"
 
    # Mid-flow contradiction: switch date, window, and cabin -> must invalidate old selection
    r3 = client.post("/chat", json={"session_id": sid, "message": "Actually make it tomorrow morning in Business instead"}).json()
    assert r3["scratchpad"]["stage"] == "OFFER_OPTIONS"
    assert r3["scratchpad"]["selected_flight_id"] is None
    assert r3["scratchpad"]["awaiting_confirmation"] is False
    assert r3["scratchpad"]["target_date"] == "2026-12-07"
    assert r3["scratchpad"]["time_window"] == "morning"
    assert r3["scratchpad"]["fare_class"] == "Business"
    assert r3["scratchpad"]["offered_flights"][0]["flight_id"] == "SL-420"
    assert r3["scratchpad"]["offered_flights"][0]["fare_difference_inr"] == 7500
 
 
def test_hybrid_rag_policy_question_returns_citation():
    sid = "test-policy"
    client.post(f"/reset/{sid}")
 
    r = client.post("/chat", json={"session_id": sid, "message": "Is there a fee if I switch to Business class?"}).json()
    assert "Policy §3.2" in r["policy_citations"]
    assert "7,500" in r["reply"]
 
 
def test_ambiguous_last_name_disambiguation():
    sid = "test-ambiguous"
    client.post(f"/reset/{sid}")
 
    r = client.post("/chat", json={"session_id": sid, "message": "My last name is Verma, flying from Delhi"}).json()
    assert r["scratchpad"]["stage"] == "DISAMBIGUATE"
    assert "Policy §5.1" in r["policy_citations"]
    assert "AI902Y" in r["reply"] and "AI903Z" in r["reply"]
 
 
def test_on_time_booking_rejected():
    sid = "test-on-time"
    client.post(f"/reset/{sid}")
 
    r = client.post("/chat", json={"session_id": sid, "message": "My PNR is AI904W"}).json()
    assert "Policy §1.1" in r["policy_citations"]
    assert "ON_TIME" in r["reply"]
    assert r["scratchpad"]["pnr"] is None
 
 
def test_sold_out_window_fallback():
    sid = "test-sold-out"
    client.post(f"/reset/{sid}")
 
    r = client.post("/chat", json={"session_id": sid, "message": "PNR is AI905V, need afternoon Economy Flex"}).json()
    assert "Policy §4.1" in r["reply"]
    assert r["scratchpad"]["stage"] == "OFFER_OPTIONS"
    offered_ids = [f["flight_id"] for f in r["scratchpad"]["offered_flights"]]
    assert "SL-502" in offered_ids
 
 
def test_out_of_scope_guardrail():
    sid = "test-oos"
    client.post(f"/reset/{sid}")
 
    r = client.post("/chat", json={"session_id": sid, "message": "Book me a 5 star hotel near Mumbai airport"}).json()
    assert "Policy §6.1" in r["policy_citations"]
 
 
def test_confirmation_denial_keeps_ticket_unchanged():
    sid = "test-deny"
    client.post(f"/reset/{sid}")
 
    client.post("/chat", json={"session_id": sid, "message": "PNR is AI901X, evening Economy Flex"})
    client.post("/chat", json={"session_id": sid, "message": "Select SL-412"})
    r3 = client.post("/chat", json={"session_id": sid, "message": "No, cancel that"}).json()
    assert r3["scratchpad"]["awaiting_confirmation"] is False
    assert r3["scratchpad"]["selected_flight_id"] is None
    assert r3["scratchpad"]["confirmation_id"] is None