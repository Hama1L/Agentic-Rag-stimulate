"""
Shared helpers for the RAG pipeline using Google's free Gemini API.
"""

import os
import tiktoken
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env
load_dotenv()

# Initialize the official Gemini client
# It automatically reads GEMINI_API_KEY from your environment
client = genai.Client()

# Set free-tier capable models
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
ENCODING = tiktoken.get_encoding("cl100k_base")

def chunk_text(text, chunk_size=500, overlap=75):
    """
    Splits text into overlapping token windows.
    """
    tokens = ENCODING.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunks.append(ENCODING.decode(chunk_tokens))
        start += chunk_size - overlap
    return chunks

def embed_texts(texts):
    """
    Batches a list of strings into Gemini embedding calls.
    """
    # Gemini handles batch lists directly
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts
    )
    
    # Extract the raw vector lists from the response objects
    return [item.values for item in response.embeddings]

def build_prompt(question, retrieved_chunks):
    """
    Stuffs retrieved chunks into system instructions format.
    """
    context = "\n\n---\n\n".join(
        f"[Source {i+1}: {c['source']}]\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    system = (
        "Answer the user's question using ONLY the context below. "
        "If the context doesn't contain the answer, say you don't know "
        "— do not make anything up. Cite sources like [Source 1] inline.\n\n"
        f"Context:\n{context}"
    )
    return system

def generate_answer(question, retrieved_chunks):
    """
    Generates the final grounded completion using Gemini.
    """
    system_instruction = build_prompt(question, retrieved_chunks)
    
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=question,
        config={
            "system_instruction": system_instruction,
            "temperature": 0.2
        }
    )
    return response.text