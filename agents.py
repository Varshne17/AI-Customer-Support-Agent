"""LangGraph multi-agent workflow:
Intent -> Retrieval -> Resolution -> Quality -> (Finalize | Escalation)"""
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from llm import ask_json
from ingest import get_collection

INTENTS = ["order_tracking", "refund", "cancellation", "product_info", "technical_issue", "general"]
ACTION_INTENTS = {"refund", "cancellation"}   # consequential -> human approval
MAX_DISTANCE = 0.65                            # cosine distance; higher = less relevant
MIN_CONFIDENCE = 0.6

class State(TypedDict, total=False):
    query: str
    history: str
    intent: str
    sentiment: str
    human_requested: bool
    sensitive: bool
    sources: List[dict]
    context: str
    answer: str
    confidence: float
    can_answer: bool
    grounded: bool
    escalate: bool
    reason: str
    needs_approval: bool
    status: str

def intent_agent(s: State) -> State:
    r = ask_json(f"""You are the Intent Detection Agent of an e-commerce support system.
Conversation so far:\n{s.get('history','')}\nNew customer message: {s['query']}
Return JSON: {{"intent": one of {INTENTS}, "sentiment": "positive|neutral|negative",
"human_requested": true if the customer asks for a human/manager/agent,
"sensitive": true if it is a serious complaint, legal threat, fraud or safety issue}}""")
    intent = r.get("intent") if r.get("intent") in INTENTS else "general"
    return {"intent": intent, "sentiment": r.get("sentiment", "neutral"),
            "human_requested": bool(r.get("human_requested")), "sensitive": bool(r.get("sensitive"))}

def retrieval_agent(s: State) -> State:
    res = get_collection().query(query_texts=[s["query"]], n_results=4)
    sources = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if dist <= MAX_DISTANCE:
            sources.append({"text": doc, "source": meta["source"], "page": meta["page"], "distance": round(dist, 3)})
    context = "\n\n".join(f"[{x['source']} p{x['page']}] {x['text']}" for x in sources)
    return {"sources": sources, "context": context}

def resolution_agent(s: State) -> State:
    if not s["sources"]:
        return {"answer": "", "confidence": 0.0, "can_answer": False}
    r = ask_json(f"""You are the Resolution Agent. Answer the customer using ONLY the policy text below.
Never invent order details, dates or policies. If the text does not answer the question, set can_answer to false.
Be friendly and under 80 words. Mention the document name in brackets, e.g. [refund_policy.pdf].
Policy text:\n{s['context']}\n\nConversation:\n{s.get('history','')}\nCustomer: {s['query']}
Return JSON: {{"answer": str, "can_answer": bool, "confidence": number 0-1}}""")
    return {"answer": r.get("answer", ""), "can_answer": bool(r.get("can_answer")),
            "confidence": float(r.get("confidence", 0))}

def quality_agent(s: State) -> State:
    if not s.get("answer"):
        return {"grounded": False}
    r = ask_json(f"""You are the Quality Agent. Check if every claim in the ANSWER is supported by the POLICY TEXT.
POLICY TEXT:\n{s['context']}\n\nANSWER:\n{s['answer']}
Return JSON: {{"grounded": bool, "issues": str}}""")
    return {"grounded": bool(r.get("grounded"))}

def escalation_agent(s: State) -> State:
    reasons = []
    if s.get("human_requested"): reasons.append("Customer asked for a human")
    if s.get("sensitive"): reasons.append("Sensitive complaint")
    if not s.get("sources"): reasons.append("No relevant policy found in knowledge base")
    elif not s.get("can_answer"): reasons.append("Knowledge base cannot answer this")
    elif s.get("confidence", 0) < MIN_CONFIDENCE: reasons.append("Low confidence")
    if s.get("answer") and not s.get("grounded"): reasons.append("Answer failed quality check")
    approval = s.get("intent") in ACTION_INTENTS and any(w in s["query"].lower() for w in
               ["refund", "cancel", "return", "money back"])
    if approval: reasons.append("Consequential action needs human approval")
    msg = s.get("answer", "")
    if not msg or reasons and reasons != ["Consequential action needs human approval"]:
        msg = "I can’t fully resolve this myself, so I’ve passed it to a human agent who will follow up shortly."
    elif approval:
        msg += "\n\nA human agent will review and approve this request before any refund or cancellation is made."
    return {"escalate": True, "reason": "; ".join(reasons), "needs_approval": approval,
            "answer": msg, "status": "escalated"}

def finalize(s: State) -> State:
    return {"escalate": False, "needs_approval": False, "status": "resolved", "reason": ""}

def after_intent(s: State) -> str:
    return "escalate" if s.get("human_requested") or s.get("sensitive") else "retrieve"

def after_quality(s: State) -> str:
    ok = (s.get("sources") and s.get("can_answer") and s.get("grounded")
          and s.get("confidence", 0) >= MIN_CONFIDENCE and s["intent"] not in ACTION_INTENTS)
    return "finalize" if ok else "escalate"

g = StateGraph(State)
g.add_node("intent", intent_agent); g.add_node("retrieve", retrieval_agent)
g.add_node("resolve", resolution_agent); g.add_node("quality", quality_agent)
g.add_node("escalate", escalation_agent); g.add_node("finalize", finalize)
g.set_entry_point("intent")
g.add_conditional_edges("intent", after_intent, {"escalate": "escalate", "retrieve": "retrieve"})
g.add_edge("retrieve", "resolve"); g.add_edge("resolve", "quality")
g.add_conditional_edges("quality", after_quality, {"finalize": "finalize", "escalate": "escalate"})
g.add_edge("escalate", END); g.add_edge("finalize", END)
workflow = g.compile()
