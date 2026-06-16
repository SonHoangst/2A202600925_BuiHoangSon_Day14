import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

# Cấu hình file vector store đã copy sang Lab14
VECTOR_STORE_FILE = Path(__file__).parent.parent.parent / "data" / "vector_store.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity từ file JSON local.
    """
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode(query).tolist()

    if not VECTOR_STORE_FILE.exists():
        print(f"Error: Fallback JSON vector store file {VECTOR_STORE_FILE} does not exist.")
        return []

    try:
        chunks = json.loads(VECTOR_STORE_FILE.read_text(encoding="utf-8"))
        q_vec = np.array(query_embedding)
        
        results = []
        for chunk in chunks:
            if "embedding" not in chunk:
                continue
            c_vec = np.array(chunk["embedding"])
            
            dot_product = np.dot(q_vec, c_vec)
            norm_q = np.linalg.norm(q_vec)
            norm_c = np.linalg.norm(c_vec)
            
            if norm_q > 0 and norm_c > 0:
                score = dot_product / (norm_q * norm_c)
            else:
                score = 0.0
                
            results.append({
                "content": chunk["content"],
                "score": float(score),
                "metadata": chunk["metadata"]
            })
            
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
        
    except Exception as local_err:
        print(f"Local semantic search failed: {local_err}")
        return []
