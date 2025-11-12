"""
RADA Chatbot API - FastAPI Backend
"""
import os
import re
import uuid
from datetime import datetime
from typing import Optional, Dict, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
from pinecone import Pinecone
import tiktoken

from API_STORE import PINECONE_API_KEY, OPENAI_API_KEY

# --------------------------------------------------------------
# Configuration
# --------------------------------------------------------------
INDEX_NAME = "rada-chatbot-data-new-384"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OPENAI_MODEL = "gpt-4o"
TOP_K = 30
MAX_TOKENS = 4000

# API Keys from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Global model storage
models = {}

# --------------------------------------------------------------
# Pydantic Models
# --------------------------------------------------------------
class ChatMessage(BaseModel):
    message: str = Field(..., description="User's question or message")
    user_id: str = Field(..., description="Unique identifier for the user")
    session_id: str = Field(..., description="Session identifier for conversation tracking")
    debug: bool = Field(default=False, description="Enable debug mode")

class ChatResponse(BaseModel):
    response: str
    session_id: str
    user_id: str
    timestamp: str
    debug_info: Optional[Dict] = None

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    models_loaded: bool
    pinecone_connected: bool

# --------------------------------------------------------------
# Session Storage (In-memory - use Redis for production)
# --------------------------------------------------------------
session_history: Dict[str, List[Dict]] = {}

def add_to_history(session_id: str, user_id: str, message: str, response: str):
    """Store conversation in session history"""
    if session_id not in session_history:
        session_history[session_id] = []
    
    session_history[session_id].append({
        "timestamp": datetime.utcnow().isoformat(),
        "user_id": user_id,
        "message": message,
        "response": response
    })
    
    # Keep only last 50 messages per session
    if len(session_history[session_id]) > 50:
        session_history[session_id] = session_history[session_id][-50:]

# --------------------------------------------------------------
# Model Initialization
# --------------------------------------------------------------
def init_models():
    """Initialize all models on startup"""
    global models
    
    print("🚀 Initializing models...")
    
    # Pinecone
    if not PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY not found in environment")
    
    pc = Pinecone(api_key=PINECONE_API_KEY)
    if INDEX_NAME not in pc.list_indexes().names():
        raise RuntimeError(f"Pinecone index '{INDEX_NAME}' not found")
    
    models['pinecone_index'] = pc.Index(INDEX_NAME)
    print(f"✅ Pinecone index '{INDEX_NAME}' connected")
    
    # Embedding model
    models['embedding_model'] = SentenceTransformer(EMBEDDING_MODEL)
    print(f"✅ Embedding model loaded: {EMBEDDING_MODEL}")
    
    # Reranker
    models['reranker'] = CrossEncoder(RERANKER_MODEL)
    print(f"✅ Reranker loaded: {RERANKER_MODEL}")
    
    # OpenAI
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not found in environment")
    
    models['openai_client'] = OpenAI(api_key=OPENAI_API_KEY)
    print(f"✅ OpenAI client ready: {OPENAI_MODEL}")
    
    print("🎉 All models initialized successfully")

# --------------------------------------------------------------
# Core Functions (from your original code)
# --------------------------------------------------------------
def expand_query(query: str) -> list:
    queries = [query]
    well_pattern = r'[A-Z]{4}\d{3}[A-Z]?:[A-Z]\d{3,4}[A-Z]?'
    wells = re.findall(well_pattern, query.upper())
    for w in wells:
        queries.extend([f"well {w}", f"production {w}"])
    for kw in ['flowstation', 'fs', 'flow station']:
        if kw in query.lower():
            queries.append(query.replace(kw, 'flowStation'))
    date_patterns = [
        r'\d{4}-\d{2}-\d{2}',
        r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
        r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}'
    ]
    for pat in date_patterns:
        dates = re.findall(pat, query, re.IGNORECASE)
        for d in dates:
            queries.append(f"date {d} production")
    return list(set(queries))

def limit_context(chunks, max_tokens=MAX_TOKENS):
    enc = tiktoken.get_encoding("cl100k_base")
    context, token_count = [], 0
    for c in chunks:
        toks = len(enc.encode(c, disallowed_special=()))
        if token_count + toks > max_tokens:
            break
        context.append(c)
        token_count += toks
    return context, token_count

def classify_intent(query: str) -> str:
    q = query.lower().strip()
    greetings = ["hi", "hello", "hey", "morning", "afternoon", "evening",
                 "what's up", "how are you", "howdy", "greetings", "rada"]
    if any(g in q for g in greetings) and len(q.split()) <= 6:
        return "greeting"
    
    knowledge_keywords = [
        "permeability", "porosity", "saturation", "darcy", "darcy's law",
        "material balance", "decline curve", "skin factor", "productivity index",
        "drive mechanism", "waterflood", "eor", "frac", "fraccing",
        "nodding donkey", "esp", "gas lift", "bsw", "gor", "api gravity",
        "bbl", "mscf", "mmscf", "stb", "boepd", "psi",
        "what is", "define", "explain", "how does", "difference between", "vs"
    ]
    if any(k in q for k in knowledge_keywords):
        return "general_knowledge"
    
    return "data"

def openai_llm_inference(client: OpenAI, system_prompt: str, user_prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1024,
            top_p=0.9
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI API error: {str(e)}")

def query_chatbot(user_question: str, debug=False) -> tuple:
    """
    Main chatbot query function
    Returns: (response_text, debug_info_dict)
    """
    debug_info = {}
    intent = classify_intent(user_question)
    debug_info['intent'] = intent
    
    # Greeting
    if intent == "greeting":
        return "Hey! I'm RADA AMS, your petroleum assistant. What can I help with?", debug_info
    
    # General knowledge
    if intent == "general_knowledge":
        system = (
            "You are a senior reservoir engineer. "
            "Answer clearly and concisely. Use LaTeX for equations. "
            "Never invent data."
        )
        response = openai_llm_inference(models['openai_client'], system, user_question)
        return response, debug_info
    
    # Data query (RAG)
    expanded = expand_query(user_question)
    debug_info['expanded_queries'] = expanded[:3]
    
    all_chunks, all_meta = [], []
    for q in expanded[:3]:
        vec = models['embedding_model'].encode(q).tolist()
        res = models['pinecone_index'].query(vector=vec, top_k=TOP_K // 3, include_metadata=True)
        for match in res.matches:
            text = match.metadata.get("text", "")
            if text:
                all_chunks.append(text)
                all_meta.append(match.metadata)
    
    if not all_chunks:
        return "No production data found for your query.", debug_info
    
    # Deduplicate
    seen = set()
    uniq_chunks, uniq_meta = [], []
    for c, m in zip(all_chunks, all_meta):
        if c not in seen:
            seen.add(c)
            uniq_chunks.append(c)
            uniq_meta.append(m)
    
    debug_info['chunks_retrieved'] = len(uniq_chunks)
    
    # Rerank
    pairs = [(user_question, doc) for doc in uniq_chunks]
    scores = models['reranker'].predict(pairs)
    ranked = sorted(zip(uniq_chunks, uniq_meta, scores), key=lambda x: x[2], reverse=True)
    chunks_r, meta_r = [c for c, _, _ in ranked], [m for _, m, _ in ranked]
    
    # Limit context
    limited, used = limit_context(chunks_r, MAX_TOKENS)
    debug_info['chunks_used'] = len(limited)
    debug_info['tokens_used'] = used
    
    # Build context
    parts = []
    for chunk, meta in zip(limited, meta_r[:len(limited)]):
        header = f"[Collection: {meta.get('collection','?')}]"
        if meta.get('asset'):
            header += f" [Asset: {meta['asset']}]"
        if meta.get('flowStation') or meta.get('flowstation'):
            fs = meta.get('flowStation') or meta.get('flowstation')
            header += f" [Flowstation: {fs}]"
        if meta.get('date') or meta.get('productionDate'):
            d = meta.get('date') or meta.get('productionDate')
            header += f" [Date: {d}]"
        parts.append(f"{header}\n{chunk}")
    context = "\n\n---\n\n".join(parts)
    
    prompt = f"""You are analyzing petroleum production data.

**INSTRUCTIONS**
1. Answer only from the context below.
2. Cite exact values with units.
3. If data is missing, say so.
4. Include well, flowstation, date, values.
5. Verify dates match the request.
6. Analyze every record.

**CONTEXT**
{context}

**QUESTION**
{user_question}

**ANSWER**"""
    
    response = openai_llm_inference(
        models['openai_client'],
        "You are a petroleum data analyst. Be precise, cite data, use units.",
        prompt
    )
    
    return response, debug_info

# --------------------------------------------------------------
# FastAPI App with Lifespan
# --------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("🌟 Starting RADA API...")
    init_models()
    yield
    # Shutdown
    print("👋 Shutting down RADA API...")

app = FastAPI(
    title="RADA Chatbot API",
    description="Petroleum production data assistant with RAG capabilities",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------
# API Endpoints
# --------------------------------------------------------------
@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "models_loaded": len(models) > 0,
        "pinecone_connected": 'pinecone_index' in models
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "models_loaded": len(models) == 4,
        "pinecone_connected": 'pinecone_index' in models
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(chat_msg: ChatMessage):
    """
    Main chat endpoint
    
    Args:
        message: User's question
        user_id: Unique user identifier
        session_id: Session identifier for conversation tracking
        debug: Enable debug information
    
    Returns:
        ChatResponse with answer and metadata
    """
    try:
        # Validate models are loaded
        if not models:
            raise HTTPException(status_code=503, detail="Models not initialized")
        
        # Process query
        response_text, debug_info = query_chatbot(
            chat_msg.message, 
            debug=chat_msg.debug
        )
        
        # Store in history
        add_to_history(
            chat_msg.session_id,
            chat_msg.user_id,
            chat_msg.message,
            response_text
        )
        
        # Build response
        response = ChatResponse(
            response=response_text,
            session_id=chat_msg.session_id,
            user_id=chat_msg.user_id,
            timestamp=datetime.utcnow().isoformat(),
            debug_info=debug_info if chat_msg.debug else None
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}")
async def get_history(session_id: str, limit: int = 10):
    """Get conversation history for a session"""
    if session_id not in session_history:
        return {"session_id": session_id, "history": []}
    
    history = session_history[session_id][-limit:]
    return {
        "session_id": session_id,
        "history": history,
        "count": len(history)
    }

@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """Clear conversation history for a session"""
    if session_id in session_history:
        del session_history[session_id]
        return {"message": f"History cleared for session {session_id}"}
    return {"message": "Session not found"}

# --------------------------------------------------------------
# Run server
# --------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=False
    )