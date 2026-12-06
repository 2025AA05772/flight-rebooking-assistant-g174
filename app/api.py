from typing import Any, Dict, List
from fastapi import FastAPI
from pydantic import BaseModel
 
from backend.mock_db import MockAirlineDB
from backend.tools import build_backend_tools, get_tool_schemas
from core.agent import ReActRebookingAgent
from core.memory import WorkingMemoryManager
from core.retriever import HybridPolicyRetriever
from core.slot_extractor import SlotExtractor
 
app = FastAPI(
    title="Flight Rebooking Assistant API (Group 174)",
    version="1.0.0",
)
 
# Initialize shared modular components (Members 1, 2, and 3)
db = MockAirlineDB()
tools = build_backend_tools(db)
memory_manager = WorkingMemoryManager()
slot_extractor = SlotExtractor()
retriever = HybridPolicyRetriever()
agent = ReActRebookingAgent(retriever=retriever, tools=tools)
 
 
class ChatRequest(BaseModel):
    session_id: str
    message: str
 
 
class ChatResponse(BaseModel):
    session_id: str
    reply: str
    scratchpad: Dict[str, Any]
    react_trace: List[Dict[str, Any]]
    policy_citations: List[str]
 
 
@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "retriever_mode": f"bm25+{retriever.dense_mode}+rrf(k={retriever.rrf_k})",
        "registered_tools": [t["name"] for t in get_tool_schemas()] + ["lookup_policy"],
    }
 
 
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    state = memory_manager.get_or_create(req.session_id)
    memory_manager.append_turn(state, "user", req.message)
 
    # Member 1: NLU slot extraction + RAISE preference contradiction reset
    parsed = slot_extractor.parse(req.message)
    if parsed.target_date or parsed.time_window or parsed.fare_class:
        memory_manager.update_preferences(
            state,
            target_date=parsed.target_date,
            time_window=parsed.time_window,
            fare_class=parsed.fare_class,
        )
 
    # Member 2 + Member 3: ReAct tool-calling loop with Hybrid RAG & SQLite tools
    reply, trace, citations = agent.run_turn(
        state=state,
        user_message=req.message,
        parsed_turn=parsed.model_dump(),
    )
    memory_manager.append_turn(state, "assistant", reply)
 
    return ChatResponse(
        session_id=req.session_id,
        reply=reply,
        scratchpad=state.model_dump(),
        react_trace=[step.model_dump() for step in trace],
        policy_citations=citations,
    )
 
 
@app.post("/reset/{session_id}")
def reset_session(session_id: str) -> Dict[str, str]:
    memory_manager.reset_session(session_id)
    return {"status": "reset", "session_id": session_id}
 
 
@app.post("/admin/reseed")
def reseed_database() -> Dict[str, str]:
    db.init_db(force_reseed=True)
    return {"status": "reseeded"}