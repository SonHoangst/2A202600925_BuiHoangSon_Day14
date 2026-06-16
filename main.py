import asyncio
import json
import os
import time

from engine.runner import BenchmarkRunner
from agent.main_agent import MainAgent
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge

async def run_benchmark_with_results(agent_version: str):
    print(f"🚀 Khởi động Benchmark cho {agent_version}...")

    if not os.path.exists("data/golden_set.jsonl"):
        print("❌ Thiếu data/golden_set.jsonl. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return None, None

    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if not dataset:
        print("❌ File data/golden_set.jsonl rỗng. Hãy tạo ít nhất 1 test case.")
        return None, None

    # Khởi tạo các components thật
    runner = BenchmarkRunner(
        agent=MainAgent(), 
        evaluator=RetrievalEvaluator(), 
        judge=LLMJudge()
    )
    
    # Xử lý toàn bộ dataset (50 câu) theo yêu cầu Lab
    # dataset = dataset[:10]
    
    results = await runner.run_all(dataset, batch_size=1)

    total = len(results)
    summary = {
        "metadata": {"version": agent_version, "total": total, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
        "metrics": {
            "avg_score": sum(r["judge"]["final_accuracy"] for r in results) / total,
            "hit_rate": sum(r["retrieval"]["hit_rate"] for r in results) / total,
            "mrr": sum(r["retrieval"]["mrr"] for r in results) / total,
            "agreement_rate": sum(r["judge"]["agreement_rate"] for r in results) / total
        }
    }
    return results, summary

async def run_benchmark(version):
    _, summary = await run_benchmark_with_results(version)
    return summary

async def main():
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    
    # Trong Lab14 ta chỉ cần chạy 1 lần bản V1 (Standalone Day08 RAG)
    results, summary = await run_benchmark_with_results("Agent_DrugLaw_V1")
    
    if not summary:
        print("❌ Không thể chạy Benchmark. Kiểm tra lại data/golden_set.jsonl.")
        return

    print("\n📊 --- KẾT QUẢ BENCHMARK (STANDALONE RAG) ---")
    print(f"Accuracy: {summary['metrics']['avg_score']:.2f}/5.0")
    print(f"Hit Rate: {summary['metrics']['hit_rate']:.2f}")
    print(f"MRR:      {summary['metrics']['mrr']:.2f}")
    print(f"Agreement Rate: {summary['metrics']['agreement_rate']:.2f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        
    print("✅ Đã lưu báo cáo thành công vào thư mục 'reports/'.")

if __name__ == "__main__":
    asyncio.run(main())
