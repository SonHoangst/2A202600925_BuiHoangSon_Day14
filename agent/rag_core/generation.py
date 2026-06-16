import os
from dotenv import load_dotenv

load_dotenv()

from .retrieval import retrieve

TOP_K = 3
TOP_P = 0.9
TEMPERATURE = 0.3

SYSTEM_PROMPT = """Answer the following question comprehensively in Vietnamese.
For every statement of fact or claim, immediately insert a citation in brackets
linking to the specific source.

If the information is not explicitly stated in the provided context or knowledge
base, state 'Tôi không thể xác minh thông tin này từ nguồn hiện có' rather than guessing.

Rules:
- Only use information from the provided context
- Every factual claim MUST have a citation
- If context is insufficient, say so clearly
- Structure your answer with clear paragraphs"""

def format_context(chunks: list[dict]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        metadata = chunk.get("metadata") or {}
        source = metadata.get("source", f"Source {i}")
        doc_type = metadata.get("type", "unknown")
        context_parts.append(
            f"[Document {i} | Source: {source} | Type: {doc_type}]\n{chunk['content']}"
        )
    return "\n---\n".join(context_parts)

def generate_with_citation(query: str, top_k: int = TOP_K) -> dict:
    # 1. Retrieve
    chunks = retrieve(query, top_k=top_k)

    # 2. Format context
    context = format_context(chunks)

    # 3. Build prompt
    user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"

    # 4. Call LLM via Groq (ưu tiên) hoặc Github Models
    groq_key = os.getenv("GROQ_API_KEY")
    github_token = os.getenv("GITHUB_TOKEN")
    
    from openai import OpenAI
    if groq_key:
        client = OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1"
        )
        model_name = "llama-3.1-8b-instant"
    elif github_token:
        client = OpenAI(
            api_key=github_token,
            base_url="https://models.inference.ai.azure.com"
        )
        model_name = "gpt-4o-mini"
    else:
        raise ValueError("Thiếu API KEY!")

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )
    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": chunks
    }
