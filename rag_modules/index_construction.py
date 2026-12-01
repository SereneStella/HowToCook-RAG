import os
import json
import datetime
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
        self.chunks = []  # 保存 chunks 列表，方便后续检索时映射

    def get_embedding_model(self):
        """懒加载：只有第一次调用时才会真正加载模型，之后直接复用"""
        if self.embeddings is None:
            self.setup_embeddings()
        return self.embeddings

    def setup_embeddings(self):
        logger.info(
            f"正在加载嵌入模型: {self.model_name}（首次运行会下载，请耐心等待）..."
        )
        # 1. 实例化 SentenceTransformer，传入 self.model_name
        self.embeddings = SentenceTransformer(self.model_name)
        logger.info("嵌入模型加载完成！")

    def build_index(self, chunks: List[Dict[str, Any]]):
        """构建 FAISS 向量索引"""
        if not chunks:
            raise ValueError("传入的 chunks 为空，无法构建索引！")

        self.chunks = chunks  # <--- 移到这里
        logger.info(f"开始对 {len(chunks)} 个文本块进行向量化...")

        texts = [chunk["text"] for chunk in chunks]

        # 2. 调用模型生成向量 (记得加上 normalize_embeddings=True)
        # 提示：用 self.embeddings.encode(...)
        vectors = self.get_embedding_model().encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )

        # 3. 将 vectors 转换为 float32 格式（FAISS 的要求）
        vectors = np.array(vectors).astype("float32")

        # 4. 建立 FAISS 索引
        dimension = vectors.shape[1]  # 获取维度（BGE-small 是 512）
        logger.info(f"向量维度: {dimension}")
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectors)

        logger.info("FAISS 索引构建完成！")

    def save_index(self):
        """保存 FAISS 索引、chunks 和元信息到本地"""
        if self.index is None or not self.chunks:
            raise ValueError("索引或 chunks 尚未构建，无法保存")

        Path(self.index_save_path).mkdir(parents=True, exist_ok=True)

        # 1. 保存 FAISS 索引
        faiss_file = os.path.join(self.index_save_path, "faiss_index.bin")
        faiss.write_index(self.index, faiss_file)

        # 2. 保存 chunks (使用 JSONL 格式，一行一个 JSON)
        chunks_file = os.path.join(self.index_save_path, "chunks.jsonl")
        with open(chunks_file, "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        # 3. 保存元信息
        meta_file = os.path.join(self.index_save_path, "index_meta.json")
        meta = {
            "embedding_model_name": self.model_name,
            "vector_dimension": self.index.d,
            "chunk_count": self.index.ntotal,
            "build_time": datetime.datetime.now().isoformat(),
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        logger.info(
            f"✅ 索引、chunks({len(self.chunks)}个) 和元信息已保存到: {self.index_save_path}"
        )

    def load_index(self) -> bool:
        """加载并校验本地索引"""
        faiss_file = os.path.join(self.index_save_path, "faiss_index.bin")
        chunks_file = os.path.join(self.index_save_path, "chunks.jsonl")
        meta_file = os.path.join(self.index_save_path, "index_meta.json")

        if not (
            os.path.exists(faiss_file)
            and os.path.exists(chunks_file)
            and os.path.exists(meta_file)
        ):
            logger.warning("未找到完整的索引文件，准备重新构建。")
            return False

        try:
            # 1. 加载元信息并校验模型名称
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("embedding_model_name") != self.model_name:
                logger.error(
                    f"❌ 模型不匹配！当前模型: {self.model_name}, 索引模型: {meta.get('embedding_model_name')}"
                )
                return False

            # 2. 加载 FAISS 索引
            self.index = faiss.read_index(faiss_file)

            # 3. 加载 chunks
            self.chunks = []
            with open(chunks_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.chunks.append(json.loads(line))

            # 4. 核心校验：数量是否对齐
            if self.index.ntotal != len(self.chunks):
                logger.error(
                    f"❌ 数据不一致！FAISS中向量数量({self.index.ntotal}) != chunks文本数量({len(self.chunks)})"
                )
                return False

            logger.info(
                f"✅ 成功加载索引！共 {len(self.chunks)} 个 chunks，维度 {self.index.d}"
            )
            return True

        except Exception as e:
            logger.error(f"❌ 加载索引时发生异常: {e}")
            return False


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
