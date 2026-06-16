# Báo cáo Cá nhân (Individual Reflection)

**Họ và tên:** Bui Ho
**Vai trò trong nhóm:** AI Engineer / Data Engineer
**Mã Sinh viên:** (Cập nhật sau)

## 1. Công việc đã đóng góp
- Xây dựng **Synthetic Data Generator (SDG)** tự động với hơn 50 câu hỏi chất lượng cao bao quát Luật phòng chống ma túy và tin tức thực tế.
- Chuyển đổi và thiết lập **RAG Core Pipeline** (Tách `Retrieval` và `Generation` độc lập) để cho phép kết nối đánh giá.
- Phát triển hệ thống **Multi-Judge Engine** sử dụng `Groq API` (Llama-3.1-8B và Llama-3.3-70B) để thực hiện tính điểm Consensus (Đồng thuận) một cách khách quan.
- Viết kịch bản chống Rate Limit hiệu quả với Async batching (sleep 7s) giúp xử lý khối lượng lớn 150 API calls mượt mà.
- Phân tích và viết báo cáo lỗi (Failure Clustering & Root Cause Analysis) để chỉ ra điểm nghẽn của Pipeline hiện tại.

## 2. Bài học rút ra (Lessons Learned)
- **Rate Limits có thể giết chết hệ thống trong môi trường Production:** Bài học xương máu khi chạy Benchmark trên Github Models là phải luôn có kịch bản xử lý lỗi 429 và sử dụng các cơ chế queuing/batching với delay hợp lý.
- **Out-of-context Handling (Tránh "ăn nói xà lơ"):** Các mô hình Generative rất "ngoan", cố gắng tìm mọi cách để làm hài lòng người dùng nên dễ mắc lỗi over-answering. Phải xây dựng Guardrail chặt chẽ ngay từ system prompt để ngắt ngang khi cần.
- **Tầm quan trọng của Retrieval:** Hit Rate chỉ đạt 56% chỉ ra rằng Dù LLM có xịn đến đâu, nếu thuật toán Search (Retrieval) kém thì Agent vẫn trả lời sai. Cần cải tiến phương thức cắt đoạn (Chunking) theo Semantic thay vì Fixed-size và áp dụng các mô hình Reranker.

## 3. Khó khăn gặp phải và Cách giải quyết
- **Khó khăn:** Giới hạn quota của API miễn phí (Github Models) hết nhanh khi test liên tục 50 câu x 3 mô hình.
- **Giải quyết:** Linh hoạt chuyển đổi module `llm_judge.py` và `generation.py` sang dùng `Groq API` với model llama-3. Tận dụng tốc độ phản hồi tính bằng ms của Groq và tinh chỉnh thời gian chờ Async để xử lý triệt để bài toán thắt cổ chai API.
