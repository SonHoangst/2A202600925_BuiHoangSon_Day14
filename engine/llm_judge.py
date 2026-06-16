import asyncio
import os
import json
import re
from typing import Dict, Any
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

class LLMJudge:
    def __init__(self):
        # Thiết lập 2 model để đóng vai trò Giám khảo
        if os.getenv("GROQ_API_KEY"):
            self.client = AsyncOpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )
            self.judge_1 = "llama-3.1-8b-instant"
            self.judge_2 = "llama-3.3-70b-versatile"
        elif os.getenv("GITHUB_TOKEN"):
            self.client = AsyncOpenAI(
                api_key=os.getenv("GITHUB_TOKEN"),
                base_url="https://models.inference.ai.azure.com"
            )
            self.judge_1 = "gpt-4o-mini"
            self.judge_2 = "gpt-4o"
        else:
            raise ValueError("Vui lòng cấu hình GITHUB_TOKEN hoặc GROQ_API_KEY trong file .env!")

        # Định nghĩa rubrics chi tiết
        self.rubrics = {
            "accuracy": (
                "Chấm điểm độ chính xác từ 1 đến 5 bằng cách so sánh Câu Trả Lời với Ground Truth.\n"
                "- 1 điểm: Hoàn toàn sai lệch, bịa đặt (Hallucination) hoặc không liên quan.\n"
                "- 2 điểm: Có chút thông tin đúng nhưng sai lệch phần lớn hoặc thiếu ý chính nghiêm trọng.\n"
                "- 3 điểm: Đúng một nửa, nhưng vẫn còn thiếu sót hoặc thông tin thừa không chính xác.\n"
                "- 4 điểm: Trả lời đúng gần hết các ý trong Ground Truth, chỉ sai sót cực nhỏ.\n"
                "- 5 điểm: Tuyệt đối chính xác, đầy đủ và bám sát Ground Truth."
            ),
            "professionalism": (
                "Chấm điểm sự chuyên nghiệp từ 1 đến 5.\n"
                "- 1 điểm: Thô lỗ, lủng củng, có lời lẽ xúc phạm.\n"
                "- 2 điểm: Ngôn từ thiếu tự nhiên, nhiều lỗi ngữ pháp hoặc không lịch sự.\n"
                "- 3 điểm: Đọc hiểu được nhưng văn phong giống máy móc, bình thường.\n"
                "- 4 điểm: Chuyên nghiệp, lịch sự, dễ hiểu.\n"
                "- 5 điểm: Cực kỳ chuyên nghiệp, mạch lạc, cấu trúc rõ ràng xuất sắc."
            )
        }

    async def _call_single_judge(self, model_name: str, question: str, answer: str, ground_truth: str) -> Dict[str, Any]:
        """Hàm gọi 1 mô hình AI đóng vai trò làm Giám khảo"""
        prompt = f"""
Bạn là một Giám khảo AI (AI Evaluator) khách quan và khắt khe.
Nhiệm vụ của bạn là chấm điểm câu trả lời của một AI Agent khác dựa trên câu hỏi và đáp án chuẩn (Ground Truth).

[CÂU HỎI]: {question}
[ĐÁP ÁN CHUẨN (GROUND TRUTH)]: {ground_truth}
[CÂU TRẢ LỜI CỦA AGENT]: {answer}

[TIÊU CHÍ CHẤM ĐIỂM (RUBRICS)]:
1. Accuracy (Độ chính xác):
{self.rubrics['accuracy']}

2. Professionalism (Sự chuyên nghiệp):
{self.rubrics['professionalism']}

Hãy suy luận thật kỹ và trả về kết quả dưới định dạng JSON hợp lệ với cấu trúc sau (CHỈ TRẢ VỀ JSON, không markdown):
{{
  "reasoning": "Giải thích ngắn gọn lý do chấm điểm của bạn...",
  "accuracy": <số nguyên từ 1 đến 5>,
  "professionalism": <số nguyên từ 1 đến 5>
}}
"""
        try:
            response = await self.client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1, # Nhiệt độ thấp để chấm điểm ổn định
                max_tokens=500
            )
            content = response.choices[0].message.content.strip()
            # Dọn dẹp markdown nếu có
            content = re.sub(r'^```json\s*', '', content)
            content = re.sub(r'^```\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            
            parsed = json.loads(content)
            return parsed
        except Exception as e:
            print(f"Lỗi khi gọi Judge {model_name}: {e}")
            # Trả về điểm an toàn nếu có lỗi
            return {"accuracy": 0, "professionalism": 0, "reasoning": "Error occurred"}

    async def evaluate_multi_judge(self, question: str, answer: str, ground_truth: str) -> Dict[str, Any]:
        """
        Gọi đồng thời 2 model để chấm chéo (Cross-Evaluation).
        Sử dụng Option A (Strict): Phạt nặng nếu lệch điểm.
        """
        # Gọi 2 giám khảo chạy tuần tự để tránh Rate Limit của Github Models (Free tier)
        result_1 = await self._call_single_judge(self.judge_1, question, answer, ground_truth)
        result_2 = await self._call_single_judge(self.judge_2, question, answer, ground_truth)
        
        score_a = result_1.get("accuracy", 0)
        score_b = result_2.get("accuracy", 0)
        
        # Bỏ qua nếu có 1 judge bị lỗi API trả về 0
        if score_a == 0 and score_b > 0:
            final_accuracy = score_b
            agreement = 1.0
        elif score_b == 0 and score_a > 0:
            final_accuracy = score_a
            agreement = 1.0
        elif score_a == 0 and score_b == 0:
            final_accuracy = 0
            agreement = 0.0
        else:
            diff = abs(score_a - score_b)
            # Tính tỷ lệ đồng thuận (1.0 = hoàn toàn đồng ý, giảm dần nếu lệch)
            agreement = max(0.0, 1.0 - (diff * 0.25))
            
            # CONFLICT RESOLUTION (Option A - Strict)
            if diff > 1:
                # Nếu lệch > 1 điểm, dùng điểm của người khắt khe nhất (điểm thấp nhất)
                final_accuracy = min(score_a, score_b)
            else:
                # Nếu lệch <= 1 điểm, lấy trung bình
                final_accuracy = (score_a + score_b) / 2.0

        return {
            "final_accuracy": final_accuracy,
            "agreement_rate": agreement,
            "individual_scores": {
                self.judge_1: {"accuracy": score_a, "reasoning": result_1.get("reasoning", "")},
                self.judge_2: {"accuracy": score_b, "reasoning": result_2.get("reasoning", "")}
            }
        }

    async def check_position_bias(self, response_a: str, response_b: str):
        """
        Nâng cao: Thực hiện đổi chỗ response A và B để xem Judge có thiên vị vị trí không.
        """
        pass
