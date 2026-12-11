import os, json, re
from dotenv import load_dotenv
load_dotenv()

def get_llm():
    if os.getenv("LLM_PROVIDER", "groq") == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"), temperature=0)
    from langchain_groq import ChatGroq
    return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)

LLM = get_llm()

def ask_json(prompt: str) -> dict:
    """Call the LLM and parse a JSON object from its reply."""
    text = LLM.invoke(prompt + "\n\nReply with ONLY a valid JSON object.").content
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0)) if match else {}
