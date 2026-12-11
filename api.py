"""FastAPI backend. Run: uvicorn api:app --reload"""
from fastapi import FastAPI
from pydantic import BaseModel
from agents import workflow
import db

app = FastAPI(title="AI Customer Support")
STATS = {"messages": 0, "resolved": 0, "escalated": 0}

class ChatIn(BaseModel):
    message: str
    history: str = ""

class ResolveIn(BaseModel):
    decision: str   # approved | rejected | resolved
    note: str = ""

@app.post("/chat")
def chat(body: ChatIn):
    s = workflow.invoke({"query": body.message, "history": body.history})
    STATS["messages"] += 1
    ticket_id = None
    if s["escalate"]:
        STATS["escalated"] += 1; ticket_id = db.create_ticket(s)
    else:
        STATS["resolved"] += 1
    return {"answer": s["answer"], "intent": s["intent"], "sentiment": s["sentiment"], "status": s["status"],
            "confidence": s.get("confidence", 0), "reason": s.get("reason", ""),
            "sources": s.get("sources", []), "ticket_id": ticket_id}

@app.get("/tickets")
def tickets(): return db.list_tickets()

@app.post("/tickets/{tid}/resolve")
def resolve(tid: int, body: ResolveIn):
    db.update_ticket(tid, body.decision, body.note); return {"ok": True}

@app.get("/stats")
def stats(): return STATS
