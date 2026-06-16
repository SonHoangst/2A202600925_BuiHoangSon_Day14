import asyncio
import time
from typing import List, Dict

class BenchmarkRunner:
    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge

    async def run_single_test(self, test_case: Dict) -> Dict:
        start_time = time.perf_counter()
        
        # 1. Gọi Agent
        response = await self.agent.query(test_case["question"])
        latency = time.perf_counter() - start_time
        
        # 2. Chạy Retrieval Evaluation
        expected_ids = test_case.get("expected_ids", [])
        retrieved_ids = response.get("retrieved_ids", [])
        
        if expected_ids:
            hit_rate = self.evaluator.calculate_hit_rate(expected_ids, retrieved_ids, top_k=3)
            mrr = self.evaluator.calculate_mrr(expected_ids, retrieved_ids)
        else:
            # Out-of-context questions don't have expected IDs
            hit_rate = 1.0 if not retrieved_ids else 0.0 # Good if it retrieved nothing
            mrr = 1.0 if not retrieved_ids else 0.0
            
        retrieval_scores = {"hit_rate": hit_rate, "mrr": mrr}
        
        # 3. Chạy Multi-Judge
        judge_result = await self.judge.evaluate_multi_judge(
            question=test_case["question"], 
            answer=response["answer"], 
            ground_truth=test_case["ground_truth"]
        )
        
        return {
            "test_case": test_case["question"],
            "agent_response": response["answer"],
            "latency": latency,
            "retrieval": retrieval_scores,
            "judge": judge_result,
            "status": "fail" if judge_result["final_accuracy"] < 3 else "pass"
        }

    async def run_all(self, dataset: List[Dict], batch_size: int = 5) -> List[Dict]:
        """
        Chạy song song bằng asyncio.gather với giới hạn batch_size để không bị Rate Limit.
        """
        results = []
        for i in range(0, len(dataset), batch_size):
            print(f"Running batch {i//batch_size + 1}/{(len(dataset) + batch_size - 1)//batch_size}...")
            batch = dataset[i:i + batch_size]
            tasks = [self.run_single_test(case) for case in batch]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)
            # Chờ 7 giây giữa các batch để tránh rate limit của Groq (30 RPM)
            if i + batch_size < len(dataset):
                await asyncio.sleep(7)
        return results
