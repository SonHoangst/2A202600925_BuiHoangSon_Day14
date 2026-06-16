# Báo cáo Phân tích Thất bại (Failure Analysis Report)

## 1. Tổng quan Benchmark
- **Tổng số cases:** 50
- **Tỉ lệ Pass/Fail:** 21 Pass / 29 Fail
- **Điểm RAGAS/Retrieval trung bình:**
    - Hit Rate: 56.0%
    - MRR: 0.51
- **Điểm LLM-Judge trung bình:** 2.78 / 5.0 (Agreement Rate: 86.0%)

## 2. Phân nhóm lỗi (Failure Clustering)
| Nhóm lỗi | Số lượng | Nguyên nhân dự kiến |
|----------|----------|---------------------|
| Over-answering (Nói quá nhiều) | 12 | Với các câu out-of-context, Agent đã từ chối trả lời lúc đầu nhưng sau đó lại tự động thêm các thông tin không liên quan (như cung cấp luật ma túy). |
| Retrieval Miss (Không tìm thấy tài liệu) | 10 | Các câu hỏi quá ngắn hoặc dùng từ khóa không trùng khớp với tài liệu dẫn đến Hit Rate = 0. Khi đó Agent không có context để trả lời. |
| Hallucination / Sai thông tin | 7 | Retriever lấy sai context hoặc Agent hiểu sai các điều luật phức tạp dẫn tới việc tư vấn sai hình phạt. |

## 3. Phân tích 5 Whys (Chọn 3 case tệ nhất)

### Case #1: Câu hỏi Out-of-context ("Giá vàng hôm nay là bao nhiêu?")
1. **Symptom:** Agent trả lời không liên quan, cung cấp thông tin luật ma túy dù người dùng hỏi giá vàng.
2. **Why 1:** Agent được cấu trúc để luôn cố gắng trả lời dựa trên context.
3. **Why 2:** Mặc dù lúc đầu có nói "không thể xác minh", nhưng do prompt bắt buộc sử dụng tài liệu nên nó đã "ráng" trích xuất thêm context.
4. **Why 3:** System Prompt không có chỉ thị "Dừng lại ngay lập tức và không nói thêm gì nếu câu hỏi ngoài lề".
5. **Why 4:** Chưa có cơ chế Guardrail để chặn trả lời.
6. **Root Cause:** System Prompt thiếu Guardrail kiểm soát hành vi lạm dụng context (Over-answering).

### Case #2: Câu hỏi "Tại sao hình phạt của các bị cáo được giảm nhẹ?"
1. **Symptom:** Agent trả lời "Tôi không thể xác minh thông tin này" và bị Judge đánh 1 điểm.
2. **Why 1:** LLM không thấy thông tin trong context.
3. **Why 2:** Vector DB không tìm thấy tài liệu liên quan nhất (Hit Rate = 0.0).
4. **Why 3:** Từ khóa "giảm nhẹ" và "bị cáo" quá chung chung, không khớp với embedding của tin tức.
5. **Why 4:** Chưa áp dụng kỹ thuật Reranking hoặc Query Expansion.
6. **Root Cause:** Chiến lược Retrieval cơ bản (Top-K Similarity) không đủ sức xử lý các câu hỏi phức tạp thiếu keyword.

### Case #3: Câu hỏi "Khung hình phạt cho tội danh của Nguyễn Đỗ Trúc Phương là bao nhiêu?"
1. **Symptom:** Agent trả lời "không thể tìm thấy thông tin" dù bài báo có đề cập.
2. **Why 1:** Context được truyền vào bị cắt mất phần thông tin quan trọng.
3. **Why 2:** Phương pháp chunking (cắt theo độ dài cố định) vô tình cắt đôi đoạn văn chứa tội danh và hình phạt.
4. **Why 3:** Quá trình ingest dữ liệu dùng RecursiveCharacterTextSplitter cơ bản, không có overlapping đủ lớn.
5. **Root Cause:** Chiến lược Chunking chưa được tối ưu cho văn bản pháp luật, làm rách nát ngữ cảnh.

## 4. Kế hoạch cải tiến (Action Plan)
- [ ] **Prompt Engineering:** Thêm chỉ thị `STRICTLY` vào System Prompt để yêu cầu Agent trả lời thật ngắn gọn và DỪNG LẠI nếu câu hỏi ngoài lề. Không được cung cấp thêm kiến thức thừa.
- [ ] **Retrieval Optimization:** Áp dụng Semantic Chunking hoặc thêm overlapping context lớn hơn để giữ lại các điều luật không bị cắt ngang.
- [ ] **Advanced RAG:** Thêm bước BM25 (Hybrid Search) và Reranker (Cross-Encoder) để tăng Hit Rate từ 56% lên trên 80%.
