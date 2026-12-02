import json
import logging
import sys
from pathlib import Path

# 配置日志，只看报错，屏蔽 INFO 级别的啰嗦日志
logging.basicConfig(level=logging.WARNING)

sys.path.append(str(Path(__file__).resolve().parent))
from config import settings
from rag_modules.data_preparation import DataPreparationModule
from rag_modules.index_construction import IndexConstructionModule
from rag_modules.retrieval_optimization import RetrievalOptimizationModule


def calculate_metrics(retrieved_ids, ground_truth, k=3):
    """
    计算单条数据的 Recall@K 和 MRR
    :param retrieved_ids: 检索系统返回的父文档列表（按顺序）
    :param ground_truth: 正确答案列表
    :param k: 只看前 K 个
    """
    if not ground_truth:
        return None, None  # 跳过没有标准答案的题

    top_k_retrieved = retrieved_ids[:k]

    # 计算 Recall@K：命中任意一个即为 1，否则为 0
    hit = 0
    for gt in ground_truth:
        if gt in top_k_retrieved:
            hit = 1
            break

    # 计算 MRR：找第一个命中的排名
    rr = 0.0
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in ground_truth:
            rr = 1.0 / rank
            break

    return hit, rr


def main():
    print("🏃 正在加载数据和索引...")
    data_module = DataPreparationModule(settings.DATA_PATH)
    data_module.load_documents()

    index_module = IndexConstructionModule(
        settings.EMBEDDING_MODEL_NAME, settings.INDEX_SAVE_PATH
    )
    if not index_module.load_index():
        print("❌ 未找到索引，请先运行 main.py 建库！")
        return

    retrieval_module = RetrievalOptimizationModule(
        chunks=index_module.chunks,
        vector_index=index_module.index,
        index_module=index_module,
        parent_documents=data_module.documents,
    )

    with open("evaluation_set.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    metrics = {
        "vector": {"recall_sum": 0, "mrr_sum": 0, "count": 0},
        "bm25": {"recall_sum": 0, "mrr_sum": 0, "count": 0},
        "hybrid": {"recall_sum": 0, "mrr_sum": 0, "count": 0},
    }

    print(f"🔍 开始评估，共 {len(eval_data)} 个问题...\n")

    for item in eval_data:
        query = item["query"]
        gt = item["ground_truth"]

        # 1. 仅向量检索
        v_indices = retrieval_module.vector_search(query, top_k=10)
        v_parents = []
        for idx in v_indices:
            pid = retrieval_module.chunks[idx]["parent_id"]
            file_name = retrieval_module.parent_docs_map[pid]["metadata"]["file_name"]
            if file_name not in v_parents:
                v_parents.append(file_name)

        # 2. 仅 BM25
        b_indices = retrieval_module.bm25_search(query, top_k=10)
        b_parents = []
        for idx in b_indices:
            pid = retrieval_module.chunks[idx]["parent_id"]
            file_name = retrieval_module.parent_docs_map[pid]["metadata"]["file_name"]
            if file_name not in b_parents:
                b_parents.append(file_name)

        # 3. 混合检索 (RRF)
        h_chunks = retrieval_module.hybrid_search(query, top_k=10)
        h_parents_docs = retrieval_module.get_parent_documents(h_chunks)
        h_parents = [doc["metadata"]["file_name"] for doc in h_parents_docs]

        # 计算结果
        for method, parents in [
            ("vector", v_parents),
            ("bm25", b_parents),
            ("hybrid", h_parents),
        ]:
            hit, rr = calculate_metrics(parents, gt, k=3)
            if hit is not None:
                metrics[method]["recall_sum"] += hit
                metrics[method]["mrr_sum"] += rr
                metrics[method]["count"] += 1

    # 打印最终报告
    print("=" * 50)
    print("📊 RAG 检索模块评估报告 (Top-3)")
    print("=" * 50)

    valid_count = metrics["hybrid"]["count"]
    print(f"有效测试题数（有标准答案的）: {valid_count} 题\n")

    for method, name in [
        ("vector", "仅向量检索 (Vector)"),
        ("bm25", "仅 BM25 检索"),
        ("hybrid", "混合检索 (RRF)"),
    ]:
        if valid_count > 0:
            recall = metrics[method]["recall_sum"] / valid_count
            mrr = metrics[method]["mrr_sum"] / valid_count
            print(f"🔹 {name}:")
            print(f"   Recall@3: {recall:.2%}")
            print(f"   MRR:      {mrr:.4f}\n")


if __name__ == "__main__":
    main()
