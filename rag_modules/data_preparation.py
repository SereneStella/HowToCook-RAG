import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import hashlib
import re
import uuid

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DataPreparationModule:
    def __init__(self, data_path: str):
        self.data_path = data_path
        # 我们不用 LangChain 的 Document，就用字典：
        # {"id": "相对路径的MD5", "text": "完整的Markdown内容", "metadata": {...}}
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.parent_child_map: Dict[str, str] = {}  # {子块ID: 父块ID}

    def load_documents(self) -> List[Dict[str, Any]]:
        logger.info(f"正在从 {self.data_path} 加载文档...")
        documents = []
        data_path_obj = Path(self.data_path)

        # 获取所有 md 文件
        md_files = list(data_path_obj.rglob("*.md"))
        logger.info(f"找到 {len(md_files)} 个 Markdown 文件，开始读取...")

        # 遍历每一个文件
        for md_file in md_files:
            try:
                # 1. 读取文本
                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()

                # 2. 生成唯一 ID
                # 注意：relative_to 需要在循环内部针对当前文件执行
                relative_path = md_file.relative_to(data_path_obj)
                parent_id = hashlib.md5(str(relative_path).encode("utf-8")).hexdigest()

                # 3. 存入列表
                documents.append(
                    {
                        "parent_id": parent_id,
                        "text": content,
                        "metadata": {
                            "source": str(md_file),
                            "doc_type": "parent",
                            "file_name": md_file.name,  # 顺便把文件名存下来，后面提取菜名用
                        },
                    }
                )

            except Exception as e:
                # 如果某一个文件读取失败，打印错误并跳过，不影响其他文件
                logger.error(f"读取文件 {md_file} 时出错: {e}")
                continue

        self.documents = documents
        logger.info(f"成功加载 {len(documents)} 个文档")
        return documents

    def chunk_documents(self) -> List[Dict[str, Any]]:
        logger.info("正在进行 Markdown 结构分块...")
        if not self.documents:
            raise ValueError("请先调用 load_documents 加载数据")

        chunks = []

        for doc in self.documents:
            parent_id = doc["parent_id"]
            text = doc["text"]

            # 使用正则表达式，按照 ## 或 ### 标题切分文本
            # 这里的正则解释：使用 ## 或 ### 作为分隔符
            # 注意：这里只是个简易版，你可以根据菜谱实际结构调整
            sections = re.split(r"\n(?=## )", text)

            for index, section_text in enumerate(sections):
                # 1. 为每个子块生成一个唯一的子块ID（可以用 uuid.uuid4()）
                child_id = str(uuid.uuid4())

                # 2. 存入父子映射字典
                self.parent_child_map[child_id] = parent_id

                # 3. 组装子块数据
                chunk_data = {
                    "chunk_id": child_id,
                    "parent_id": parent_id,
                    "text": section_text.strip(),
                    "metadata": {
                        "chunk_index": index,  # 在父文档中的位置
                        "source": doc["metadata"]["source"],
                        "file_name": doc["metadata"]["file_name"],
                    },
                }
                chunks.append(chunk_data)

        self.chunks = chunks
        logger.info(f"分块完成！共生成 {len(chunks)} 个子块")
        return chunks

    # 在 data_preparation.py 最下面：


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 把项目根目录加入环境变量，方便导入 config
    sys.path.append(str(Path(__file__).resolve().parent.parent))

    from config import settings

    print(f"当前数据路径: {settings.DATA_PATH}")

    # 初始化
    module = DataPreparationModule(data_path=settings.DATA_PATH)
    docs = module.load_documents()

    if len(docs) > 0:
        print("\n✅ 测试成功！")
        print(f"第一个文档的 ID: {docs[0]['parent_id']}")
        print(f"第一个文档的内容前100字:\n{docs[0]['text'][:100]}")
        chunks = module.chunk_documents()
        print(f"分块完成！共生成 {len(chunks)} 个子块")
        print(f"第一个子块的内容前100字:\n{chunks[0]['text'][:100]}")
        print(f"第一个子块的父文档 ID: {chunks[0]['parent_id']}")
    else:
        print("\n❌ 没有加载到任何文档，请检查路径。")
