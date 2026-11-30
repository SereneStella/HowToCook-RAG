import os
import logging
import faiss
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from pathlib import Path

logger = logging.getLogger(__name__)


class IndexConstructionModule:
    def __init__(self, model_name: str, index_save_path: str):
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.index = None
        self.setup_embeddings()

    def setup_embeddings(self):
        logger.info(
            f"正在加载嵌入模型: {self.model_name}（首次运行会下载，请耐心等待）..."
        )
        # 1. 实例化 SentenceTransformer，传入 self.model_name
        self.embeddings = SentenceTransformer(self.model_name)
        logger.info("嵌入模型加载完成！")

    def build_index(self, chunks: List[Dict[str, Any]]):
        """构建 FAISS 向量索引"""
        logger.info(f"开始对 {len(chunks)} 个文本块进行向量化...")

        # 1. 提取所有的文本内容
        texts = [chunk["text"] for chunk in chunks]

        # 2. 调用模型生成向量 (记得加上 normalize_embeddings=True)
        # 提示：用 self.embeddings.encode(...)
        vectors = self.embeddings.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )

        # 3. 将 vectors 转换为 float32 格式（FAISS 的要求）
        vectors = np.array(vectors).astype("float32")

        # 4. 建立 FAISS 索引
        dimension = vectors.shape[1]  # 获取维度（BGE-small 是 512）
        logger.info(f"向量维度: {dimension}")
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectors)
        # 3. 核心新增：保存 ID 映射字典！
        # 我们需要一个列表，其中下标 0 存的是第 0 个 chunk 的字典
        self.chunks = chunks  # 直接保存整个列表，下标天然对齐

        logger.info("FAISS 索引构建完成！")

    def save_index(self):
        """保存 FAISS 索引到本地"""
        if not self.index:
            raise ValueError("索引尚未构建")

        # 确保文件夹存在
        Path(self.index_save_path).mkdir(parents=True, exist_ok=True)

        # FAISS 的保存非常简单，直接写入文件
        save_file = os.path.join(self.index_save_path, "faiss_index.bin")
        faiss.write_index(self.index, save_file)
        logger.info(f"索引已保存到: {save_file}")

    def load_index(self):
        """加载本地索引"""
        save_file = os.path.join(self.index_save_path, "faiss_index.bin")
        if not os.path.exists(save_file):
            return False

        self.index = faiss.read_index(save_file)
        logger.info("索引加载成功！")
        return True


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 把项目根目录加入环境变量
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import settings

    print("=== 开始测试索引构建模块 ===")

    # 1. 伪造一点假数据（就是为了测试，不占用真实数据太多时间）
    fake_chunks = [
        {
            "chunk_id": "1",
            "parent_id": "p1",
            "text": "西红柿炒鸡蛋需要：西红柿、鸡蛋、食用油。",
        },
        {
            "chunk_id": "2",
            "parent_id": "p1",
            "text": "西红柿炒鸡蛋的操作步骤：先炒鸡蛋，再炒西红柿。",
        },
        {
            "chunk_id": "3",
            "parent_id": "p2",
            "text": "红烧肉需要：五花肉、酱油、糖、料酒。",
        },
    ]

    # 2. 初始化模块 (注意：第一次运行会下载模型，约 100MB)
    index_module = IndexConstructionModule(
        model_name=settings.EMBEDDING_MODEL_NAME,
        index_save_path=settings.INDEX_SAVE_PATH,
    )

    # 3. 构建索引
    index_module.build_index(fake_chunks)

    # 4. 保存索引
    index_module.save_index()

    # 5. 测试加载
    print("\n测试加载索引...")
    index_module.load_index()
    print("✅ 索引构建、保存、加载测试通过！")
