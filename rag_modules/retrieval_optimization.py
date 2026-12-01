import logging
from typing import List, Dict, Any
import jieba
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class RetrievalOptimizationModule:
    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        vector_index,
        index_module,
        parent_documents: List[Dict[str, Any]],
    ):
        """
        初始化检索模块
        :param chunks: 所有的子块列表（用于 BM25 和映射）
        :param vector_index: 刚才建好的 FAISS 索引
        :param embedding_model: BGE 模型（用于把问题变成向量）
        :param parent_documents: 父文档列表
        """
        self.chunks = chunks
        self.vector_index = vector_index
        self.index_module = index_module
        self.parent_docs_map = {
            doc["parent_id"]: doc for doc in parent_documents
        }  # 父文档映射

        # 建立 chunk_id 到 chunks 列表索引的映射（方便快速查找）
        # 因为我们后面 FAISS 返回的是行号，BM25 返回的也是行号
        self.id_to_index = {chunk["chunk_id"]: i for i, chunk in enumerate(chunks)}

        self.setup_bm25()

    def setup_bm25(self):
        """初始化 BM25 检索器"""
        logger.info("正在构建 BM25 索引...")
        # 1. 把所有的 chunk 文本拿出来
        texts = [chunk["text"] for chunk in self.chunks]

        # 2. 用 jieba 对中文进行分词（rank_bm25 默认按空格分词，中文不行）
        tokenized_corpus = [list(jieba.cut(text)) for text in texts]

        # 3. 实例化 BM25
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25 索引构建完成！")

    def vector_search(self, query: str, top_k: int = 5) -> List[int]:
        """向量检索：返回最相似的 top_k 个 chunk 在列表中的下标"""
        # 1. 把 query 变成向量
        query_vector = self.index_module.get_embedding_model().encode(
            [query], normalize_embeddings=True
        )

        # 2. 去 FAISS 里面搜
        # 注意：FAISS 搜出来的是 numpy 数组，我们需要转成普通的 list
        distances, indices = self.vector_index.search(query_vector, k=top_k)
        validate_indices = [i for i in indices[0] if i != -1]  # 过滤掉无效索引
        # indices[0] 就是我们要的 top_k 个下标列表
        return validate_indices

    def bm25_search(self, query: str, top_k: int = 5) -> List[int]:
        """BM25 检索：返回最相关的 top_k 个 chunk 在列表中的下标"""
        # 1. 对 query 分词
        tokenized_query = list(jieba.cut(query))

        # 2. 算分并排序
        # self.bm25.get_scores() 会返回所有文档的得分
        scores = self.bm25.get_scores(tokenized_query)

        # 3. 取分数最高的 top_k 个下标
        # 我们利用 numpy 的 argsort 来快速排序（你需要 import numpy as np）
        import numpy as np

        # argsort 是升序，我们取 [-top_k:] 然后倒序输出（[::-1]）
        top_indices = np.argsort(scores)[-top_k:][::-1]

        return top_indices.tolist()

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """混合检索：向量 + BM25 + RRF融合"""
        logger.info(f"执行混合检索, 查询: {query}")

        # 1. 分别获取两个列表的下标
        # 为了融合，我们通常会让单路多召回一些，比如各召回 10 个
        v_indices = self.vector_search(query, top_k=10)
        b_indices = self.bm25_search(query, top_k=10)

        # 2. RRF 计算分数
        rrf_scores = {}
        k = 60  # RRF 的平滑常数

        # 统计向量检索的得分
        for rank, idx in enumerate(v_indices):
            # 排名从 0 开始，公式里是 rank + 1
            score = 1.0 / (k + rank + 1)
            rrf_scores[idx] = rrf_scores.get(idx, 0) + score

        # 统计 BM25 检索的得分
        for rank, idx in enumerate(b_indices):
            score = 1.0 / (k + rank + 1)
            rrf_scores[idx] = rrf_scores.get(idx, 0) + score

        # 3. 按最终得分降序排序
        sorted_indices = sorted(
            rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True
        )

        # 4. 取前 top_k 个，并转换成完整的 chunk 字典
        final_results = []
        for idx in sorted_indices[:top_k]:
            if rrf_scores[idx] < 0.015:  # 如果分数太低，直接跳过
                continue
            chunk = self.chunks[idx].copy()
            chunk["rrf_score"] = rrf_scores[idx]  # 把分数存进去，方便调试
            final_results.append(chunk)

        logger.info(f"RRF融合完成，返回 {len(final_results)} 个结果")
        return final_results

    def get_parent_documents(
        self, retrieved_chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        根据检索到的子块，获取完整的父文档（自动去重）
        :param retrieved_chunks: hybrid_search 返回的子块列表
        :return: 去重后的完整父文档列表
        """
        if not retrieved_chunks:
            return []

        # 【改进】：统计每个父文档被命中的次数（相关性指标）
        parent_hit_count = {}
        for chunk in retrieved_chunks:
            parent_id = chunk.get("parent_id")
            if parent_id:
                parent_hit_count[parent_id] = parent_hit_count.get(parent_id, 0) + 1

        # 【改进】：按照命中次数降序排列 parent_id
        sorted_parent_ids = sorted(
            parent_hit_count.keys(), key=lambda x: parent_hit_count[x], reverse=True
        )

        parent_docs = []
        for pid in sorted_parent_ids:
            if pid in self.parent_docs_map:
                parent_docs.append(self.parent_docs_map[pid])
            else:
                logger.warning(f"警告: 找不到父文档 ID: {pid}")

        logger.info(
            f"从 {len(retrieved_chunks)} 个子块中提取出 {len(parent_docs)} 个完整菜谱，按相关度降序排列。"
        )
        return parent_docs


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import settings
    from rag_modules.index_construction import IndexConstructionModule

    # 1. 伪造子块和父文档（保持之前的 fake_chunks 不变）
    fake_chunks = [
        {
            "chunk_id": "1",
            "parent_id": "p1",
            "text": "西红柿炒鸡蛋需要：西红柿、鸡蛋。",
        },
        {
            "chunk_id": "2",
            "parent_id": "p1",
            "text": "西红柿炒鸡蛋的操作步骤：先炒鸡蛋。",
        },
        {"chunk_id": "3", "parent_id": "p2", "text": "红烧肉需要：五花肉、酱油、糖。"},
    ]

    # 新增：伪造父文档列表
    fake_parent_docs = [
        {
            "parent_id": "p1",
            "text": "【完整菜谱】西红柿炒鸡蛋\n1. 准备食材...\n2. 操作步骤...",
            "metadata": {"dish_name": "西红柿炒鸡蛋"},
        },
        {
            "parent_id": "p2",
            "text": "【完整菜谱】红烧肉\n1. 准备五花肉...\n2. 炒糖色...",
            "metadata": {"dish_name": "红烧肉"},
        },
    ]

    # 2. 初始化模块 (注意：传入新增的 parent_documents 参数)
    index_module = IndexConstructionModule(
        settings.EMBEDDING_MODEL_NAME, settings.INDEX_SAVE_PATH
    )
    index_module.build_index(fake_chunks)

    retrieval_module = RetrievalOptimizationModule(
        chunks=fake_chunks,
        vector_index=index_module.index,
        embedding_model=index_module.embeddings,
        parent_documents=fake_parent_docs,  # <--- 新增
    )

    # ... 前面的测试保留 ...

    # 6. 测试父文档映射
    print("\n--- 测试父文档映射 ---")
    # 假设我们搜出了 2 个子块（都指向 p1）
    retrieved_chunks = [
        {"chunk_id": "1", "parent_id": "p1"},
        {"chunk_id": "2", "parent_id": "p1"},
    ]
    parent_docs = retrieval_module.get_parent_documents(retrieved_chunks)
    print(f"去重后得到的父文档数量: {len(parent_docs)}")  # 预期应该是 1
    for doc in parent_docs:
        print(
            f"菜名: {doc['metadata']['dish_name']} | 完整内容前50字: {doc['text'][:50]}"
        )
