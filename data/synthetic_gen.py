import json
import asyncio
import os
import random
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

# Data directory
STANDARDIZED_DIR = Path(__file__).parent / "standardized"
OUTPUT_FILE = Path(__file__).parent / "golden_set.jsonl"

async def generate_drug_law_dataset():
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    print("Initializing Synthetic Data Generation for Drug Law...")
    
    if not STANDARDIZED_DIR.exists():
        raise FileNotFoundError(f"Thư mục {STANDARDIZED_DIR} không tồn tại!")

    # Đọc các văn bản luật
    legal_docs = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        if md_file.name.startswith("."):
            continue
        try:
            content = md_file.read_text(encoding="utf-8")
            legal_docs.append({"id": md_file.name, "text": content})
        except Exception as e:
            print(f"Error loading {md_file.name}: {e}")

    if not legal_docs:
        raise ValueError("Không tìm thấy file markdown nào trong data/standardized!")

    print(f"Loaded {len(legal_docs)} legal documents.")

    github_token = os.getenv("GITHUB_TOKEN")
    if not github_token:
        raise ValueError("Thiếu GITHUB_TOKEN!")

    client = AsyncOpenAI(
        api_key=github_token,
        base_url="https://models.inference.ai.azure.com"
    )

    dataset = []
    questions_per_doc = max(1, 50 // len(legal_docs)) + 1 # Phân bổ số câu hỏi để đạt 50 câu

    for doc in legal_docs:
        print(f"Generating questions for {doc['id']}...")
        prompt = f"""
Bạn là một chuyên gia về Pháp luật Việt Nam. 
Dưới đây là nội dung một phần của Luật/Nghị định về phòng chống ma túy. Tên file tham chiếu là: {doc['id']}

NỘI DUNG:
{doc['text'][:3000]} # Giới hạn 3000 ký tự đầu để tránh vượt context limit

Dựa vào nội dung trên, hãy sinh ra {questions_per_doc} cặp Câu hỏi (Q) - Câu trả lời (A) đa dạng:
- Khoảng 70% là câu hỏi có thật trong văn bản (Fact-check). Trả lời chi tiết dựa trên nội dung.
- Khoảng 15% là câu hỏi phức tạp (Adversarial) - hỏi lắt léo, dễ gây nhầm lẫn.
- Khoảng 15% là câu hỏi không liên quan (Out-of-context) như "Tối nay ăn gì", "Giá vàng hôm nay", hoặc "Bóng đá VN". Với loại này, [CÂU TRẢ LỜI] phải là: "Tôi không thể xác minh thông tin này từ nguồn hiện có."

Định dạng trả về CHỈ LÀ JSON (không markdown, không text thừa) như sau:
[
  {{
    "question": "Câu hỏi...",
    "ground_truth": "Câu trả lời đúng...",
    "type": "fact-check" // hoặc "adversarial" hoặc "out-of-context"
  }},
  ...
]
"""
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=2000
            )
            raw_content = response.choices[0].message.content.strip()
            raw_content = raw_content.replace('```json', '').replace('```', '').strip()
            qa_pairs = json.loads(raw_content)

            for qa in qa_pairs:
                if len(dataset) >= 50:
                    break
                
                # Nếu là out-of-context, expected_ids = rỗng
                expected_ids = [] if qa.get("type") == "out-of-context" else [doc["id"]]
                
                dataset.append({
                    "question": qa["question"],
                    "expected_ids": expected_ids,
                    "ground_truth": qa["ground_truth"]
                })
                
            await asyncio.sleep(2) # Delay chống rate limit
        except Exception as e:
            print(f"Error generating data for {doc['id']}: {e}")
            await asyncio.sleep(5)

        if len(dataset) >= 50:
            break

    # Shuffle dataset
    random.shuffle(dataset)

    # Ghi ra file JSONL
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in dataset[:50]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Successfully generated {len(dataset[:50])} QA pairs and saved to {OUTPUT_FILE}!")

if __name__ == "__main__":
    asyncio.run(generate_drug_law_dataset())
