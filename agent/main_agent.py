import asyncio
from typing import List, Dict

# Import từ RAG Core độc lập
from agent.rag_core.generation import generate_with_citation

class MainAgent:
    """
    Agent RAG về Luật Phòng chống ma túy 2021 (Được tách từ Day 08).
    """
    def __init__(self):
        self.name = "DrugLaw-RAG-v1"

    async def query(self, question: str) -> Dict:
        """
        Quy trình RAG thực tế:
        1. Gọi hàm generate_with_citation (Đồng bộ - Synchronous).
        2. Bóc tách retrieved_ids để nộp cho bộ chấm điểm.
        """
        # Hàm generate_with_citation hiện là đồng bộ, ta có thể gói nó bằng asyncio.to_thread nếu cần
        # Nhưng ở đây để đơn giản ta cứ gọi trực tiếp
        
        # Chạy RAG trong luồng riêng để không chặn event loop
        result = await asyncio.to_thread(generate_with_citation, question)
        
        answer = result.get("answer", "")
        sources = result.get("sources", [])
        
        # Bóc tách retrieved_ids từ metadata của sources
        # Mỗi chunk metadata chứa {"source": "tên_file.md", "type": "legal", ...}
        retrieved_ids = []
        contexts = []
        for chunk in sources:
            source_file = chunk.get("metadata", {}).get("source", "")
            if source_file and source_file not in retrieved_ids:
                retrieved_ids.append(source_file)
            contexts.append(chunk.get("content", ""))

        return {
            "answer": answer,
            "retrieved_ids": retrieved_ids,
            "contexts": contexts,
            "metadata": {
                "sources_used": len(sources)
            }
        }

if __name__ == "__main__":
    agent = MainAgent()
    async def test():
        resp = await agent.query("Hình phạt cho tội tàng trữ ma túy là gì?")
        print(f"Answer: {resp['answer']}")
        print(f"Retrieved IDs: {resp['retrieved_ids']}")
    asyncio.run(test())
