# AI Customer Support Automation System (LangGraph + RAG)

Agents: Intent -> Retrieval (ChromaDB + Sentence Transformers) -> Resolution -> Quality -> Escalation (human-in-the-loop).

## Run (about 10 minutes)
1. `python -m venv venv` then activate it
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env`, add a FREE key (Groq: console.groq.com, or Gemini: aistudio.google.com)
4. `python ingest.py`  (builds the vector DB from knowledge_base/*.pdf)
5. Terminal 1: `uvicorn api:app --reload`
6. Terminal 2: `streamlit run app.py`

## Try
- "I purchased a product two weeks ago, but it hasn't arrived. Can you help?"
- "How long does a refund take?" / "I want a refund for order 4821" (needs approval)
- "Let me talk to a manager" / "Do you sell laptops?" (not in KB -> escalates)

Resume bullet: Developed a multi-agent customer support automation platform using LangGraph and RAG, integrating vector search, knowledge retrieval, automated query resolution, and human-in-the-loop escalation.
