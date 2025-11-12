"""
RADA Chatbot Service - Core Logic
Contains all chatbot functionality separated from API layer
"""
import os
import re
import tiktoken
from typing import Dict, List, Tuple, Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

from API_STORE import PINECONE_API_KEY, OPENAI_API_KEY

# Load environment variables
load_dotenv()

# --------------------------------------------------------------
# Configuration
# --------------------------------------------------------------
INDEX_NAME = "rada-chatbot-data-new-384"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OPENAI_MODEL = "gpt-4o"
TOP_K = 30
MAX_TOKENS = 4000

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# --------------------------------------------------------------
# Model Initialization Functions
# --------------------------------------------------------------
def init_pinecone():
    """Initialize Pinecone index"""
    if not PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY missing in environment")
    
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    if INDEX_NAME not in pc.list_indexes().names():
        raise RuntimeError(f"Pinecone index '{INDEX_NAME}' not found. Please create it first.")
    
    index = pc.Index(INDEX_NAME)
    stats = index.describe_index_stats()
    print(f"✅ Pinecone index '{INDEX_NAME}' ready – {stats.total_vector_count} vectors")
    return index


def init_embedding_model():
    """Initialize sentence transformer embedding model"""
    print(f"📦 Loading embedding model: {EMBEDDING_MODEL}")
    return SentenceTransformer(EMBEDDING_MODEL)


def init_reranker():
    """Initialize cross-encoder reranker model"""
    print(f"📦 Loading reranker model: {RERANKER_MODEL}")
    return CrossEncoder(RERANKER_MODEL)


def init_openai():
    """Initialize OpenAI client"""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY missing in environment")
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    print(f"✅ OpenAI client ready – model: {OPENAI_MODEL}")
    return client


# --------------------------------------------------------------
# Query Processing Functions
# --------------------------------------------------------------
def expand_query(query: str) -> List[str]:
    """
    Expand query with relevant variations for better retrieval
    
    Args:
        query: Original user query
        
    Returns:
        List of query variations
    """
    queries = [query]
    
    # Well patterns (e.g., WELL123A:W1234B)
    well_pattern = r'[A-Z]{4}\d{3}[A-Z]?:[A-Z]\d{3,4}[A-Z]?'
    wells = re.findall(well_pattern, query.upper())
    for w in wells:
        queries.extend([f"well {w}", f"production {w}"])
    
    # Flowstation variations
    for kw in ['flowstation', 'fs', 'flow station']:
        if kw in query.lower():
            queries.append(query.replace(kw, 'flowStation'))
    
    # Date patterns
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


def limit_context(chunks: List[str], max_tokens: int = MAX_TOKENS) -> Tuple[List[str], int]:
    """
    Limit context to fit within token budget
    
    Args:
        chunks: List of text chunks
        max_tokens: Maximum number of tokens
        
    Returns:
        Tuple of (limited_chunks, total_tokens_used)
    """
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
    """
    Classify user intent to route to appropriate handler
    
    Args:
        query: User query
        
    Returns:
        Intent type: 'greeting', 'general_knowledge', or 'data'
    """
    q = query.lower().strip()
    
    # Greeting detection
    greetings = [
        "hi", "hello", "hey", "morning", "afternoon", "evening",
        "what's up", "how are you", "howdy", "greetings", "rada"
    ]
    if any(g in q for g in greetings) and len(q.split()) <= 6:
        return "greeting"
    
    # General knowledge detection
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
    
    # Default to data query
    return "data"


def openai_llm_inference(client: OpenAI, system_prompt: str, user_prompt: str) -> str:
    """
    Call OpenAI API for text generation
    
    Args:
        client: OpenAI client instance
        system_prompt: System instructions
        user_prompt: User query/prompt
        
    Returns:
        Generated response text
    """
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
        raise Exception(f"OpenAI API error: {str(e)}")


# --------------------------------------------------------------
# Main Query Function
# --------------------------------------------------------------
def query_chatbot(
    index,
    embedding_model,
    reranker,
    openai_client,
    user_question: str,
    debug: bool = False
) -> Tuple[str, Dict]:
    """
    Main chatbot query function - handles all query types
    
    Args:
        index: Pinecone index instance
        embedding_model: Sentence transformer model
        reranker: Cross-encoder reranker model
        openai_client: OpenAI client instance
        user_question: User's question
        debug: Whether to return debug information
        
    Returns:
        Tuple of (response_text, debug_info_dict)
    """
    debug_info = {}
    
    # Classify intent
    intent = classify_intent(user_question)
    debug_info['intent'] = intent
    
    # Handle greeting
    if intent == "greeting":
        response = "Hey! I'm RADA AMS, your petroleum assistant. What can I help with?"
        return response, debug_info
    
    # Handle general knowledge
    if intent == "general_knowledge":
        system = (
            "You are a senior reservoir engineer. "
            "Answer clearly and concisely. Use LaTeX for equations. "
            "Never invent data."
        )
        response = openai_llm_inference(openai_client, system, user_question)
        return response, debug_info
    
    # Handle data query (RAG)
    expanded = expand_query(user_question)
    debug_info['expanded_queries'] = expanded[:3]
    
    # Retrieve chunks from Pinecone
    all_chunks, all_meta = [], []
    for q in expanded[:3]:
        vec = embedding_model.encode(q).tolist()
        res = index.query(vector=vec, top_k=TOP_K // 3, include_metadata=True)
        for match in res.matches:
            text = match.metadata.get("text", "")
            if text:
                all_chunks.append(text)
                all_meta.append(match.metadata)
    
    if not all_chunks:
        return "No production data found for your query.", debug_info
    
    # Deduplicate chunks
    seen = set()
    uniq_chunks, uniq_meta = [], []
    for c, m in zip(all_chunks, all_meta):
        if c not in seen:
            seen.add(c)
            uniq_chunks.append(c)
            uniq_meta.append(m)
    
    debug_info['chunks_retrieved'] = len(uniq_chunks)
    
    # Rerank chunks
    pairs = [(user_question, doc) for doc in uniq_chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(uniq_chunks, uniq_meta, scores), key=lambda x: x[2], reverse=True)
    chunks_r, meta_r = [c for c, _, _ in ranked], [m for _, m, _ in ranked]
    
    # Limit context to token budget
    limited, used = limit_context(chunks_r, MAX_TOKENS)
    debug_info['chunks_used'] = len(limited)
    debug_info['tokens_used'] = used
    
    # Build context with metadata headers
    parts = []
    for chunk, meta in zip(limited, meta_r[:len(limited)]):
        header = f"[Collection: {meta.get('collection', '?')}]"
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
    
    # Create prompt for OpenAI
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
    
    # Get response from OpenAI
    response = openai_llm_inference(
        openai_client,
        "You are a petroleum data analyst. Be precise, cite data, use units.",
        prompt
    )
    
    return response, debug_info