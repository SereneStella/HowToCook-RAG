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


def extract_metadata(text: str, relative_path: Path) -> dict:
    """
    从菜谱的 Markdown 文本和相对路径中提取结构化元数据。
    """
    metadata = {}

    # 1. 提取分类 (取相对路径的第一层目录名)
    # 如果文件直接放在 data/cook 下，relative_path.parts 可能只有 ('xxx.md',)
    parts = relative_path.parts
    if len(parts) > 1:
        metadata["category"] = parts[0]
    else:
        metadata["category"] = "root"

    # 2. 提取菜名 (优先找 H1 标题： # xxx的做法 或 # xxx)
    dish_name = None
    # 匹配以 # 开头，紧跟空格，提取后面的文字；兼容有无“的做法”
    h1_match = re.search(r"^#\s+(.+?)(?:的做法|做法)?\s*$", text, re.MULTILINE)
    if h1_match:
        dish_name = h1_match.group(1).strip()
        metadata["dish_name_source"] = "h1"
    else:
        # 兜底方案：用文件名去掉 .md 后缀
        dish_name = relative_path.stem
        metadata["dish_name_source"] = "filename"
    metadata["dish_name"] = dish_name

    # 3. 提取难度 (数星星)
    # 兼容全角冒号和半角冒号
    diff_match = re.search(r"预估烹饪难度[:：]\s*(★+)", text)
    if diff_match:
        metadata["difficulty_stars"] = len(diff_match.group(1))
        metadata["difficulty_raw"] = diff_match.group(0)
    else:
        metadata["difficulty_stars"] = None
        metadata["difficulty_raw"] = None

    # 4. 提取卡路里 (可能没有，所以要有 else 兜底)
    cal_match = re.search(r"预估卡路里[:：]\s*(\d+)\s*大卡", text)
    if cal_match:
        metadata["calories_kcal"] = int(cal_match.group(1))
    else:
        metadata["calories_kcal"] = None

    return metadata


def clean_markdown_text(text: str) -> str:
    """清洗 Markdown 文本：去除图片和固定模板废话"""
    # 1. 去掉 Markdown 图片: ![xxx](yyy)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # 2. 去掉文末的统一模板语
    text = re.sub(
        r"如果您遵循本指南.*?(?:Issue|Pull request).*$",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # 3. 将连续 3 个及以上的换行压缩为 2 个（保持段落）
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class DataPreparationModule:
    # 加上这个映射字典，把英文文件夹映射成中文分类
    CATEGORY_MAPPING = {
        "meat_dish": "荤菜",
        "vegetable_dish": "素菜",
        "soup": "汤品",
        "dessert": "甜品",
        "breakfast": "早餐",
        "staple": "主食",
        "aquatic": "水产",
        "condiment": "调料",
        "drink": "饮品",
    }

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
                # 1. 读取并清洗文本
                with open(md_file, "r", encoding="utf-8") as f:
                    raw_content = f.read()
                content = clean_markdown_text(raw_content)

                # 2. 生成唯一 ID
                # 注意：relative_to 需要在循环内部针对当前文件执行
                relative_path = md_file.relative_to(data_path_obj)
                parent_id = hashlib.md5(str(relative_path).encode("utf-8")).hexdigest()

                # 3. 提取额外元数据 (调用我们刚才写的纯函数)
                extra_meta = extract_metadata(content, relative_path)

                # 4. 组装完整的 metadata
                metadata = {
                    "source": str(md_file),
                    "doc_type": "parent",
                    "file_name": md_file.name,
                }
                metadata.update(extra_meta)  # 把提取的菜名、难度等合并进去

                # 5. 存入列表
                documents.append(
                    {
                        "parent_id": parent_id,
                        "text": content,
                        "metadata": metadata,
                    }
                )

            except Exception as e:
                # 如果某一个文件读取失败，打印错误并跳过，不影响其他文件
                logger.error(f"读取文件 {md_file} 时出错: {e}")
                continue

        self.documents = documents
        logger.info(f"成功加载 {len(documents)} 个文档")
        return documents

    def _extract_category(self, md_file: Path) -> str:
        """从文件路径中提取中文分类"""
        # 比如路径是 data/cook/meat_dish/红烧肉.md，我们提取父目录名
        for part in md_file.parts:
            if part in self.CATEGORY_MAPPING:
                return self.CATEGORY_MAPPING[part]
        return "其他"

    def _extract_difficulty(self, content: str) -> str:
        """从文本中提取星级难度"""
        star_match = re.search(r"★+", content)
        if star_match:
            star_count = len(star_match.group())
            difficulty_map = {
                5: "非常困难",
                4: "困难",
                3: "中等",
                2: "简单",
                1: "非常简单",
            }
            return difficulty_map.get(star_count, "未知")
        return "未知"

    def chunk_documents(self) -> List[Dict[str, Any]]:
        logger.info("正在进行 Markdown 结构分块...")
        if not self.documents:
            raise ValueError("请先调用 load_documents 加载数据")

        chunks = []

        for doc in self.documents:
            parent_id = doc["parent_id"]
            parent_meta = doc["metadata"]
            text = doc["text"]

            # 按 H2 (## ) 切分
            sections = re.split(r"\n(?=## )", text)

            for index, section_text in enumerate(sections):
                text_str = section_text.strip()

                # 1. 过滤空块
                if not text_str:
                    continue

                # 2. 提取块标题
                if index == 0:
                    section_title = "__overview__"
                else:
                    # 从 "## 必备原料和工具\n..." 提取 "必备原料和工具"
                    title_match = re.match(r"^##\s+(.+?)$", text_str, re.MULTILINE)
                    section_title = (
                        title_match.group(1).strip()
                        if title_match
                        else f"section_{index}"
                    )

                # 3. 生成稳定的 chunk_id (替代 uuid)
                id_str = f"{parent_id}::{index}::{section_title}"
                child_id = hashlib.md5(id_str.encode("utf-8")).hexdigest()

                # 4. 存入父子映射字典
                self.parent_child_map[child_id] = parent_id

                # 5. 组装子块数据 (继承父文档元数据)
                chunk_meta = {
                    "chunk_index": index,
                    "section_title": section_title,
                    "char_len": len(text_str),
                    "source": parent_meta.get("source"),
                    "file_name": parent_meta.get("file_name"),
                    "dish_name": parent_meta.get("dish_name"),
                    "category": parent_meta.get("category"),
                    "difficulty_stars": parent_meta.get("difficulty_stars"),
                    "calories_kcal": parent_meta.get("calories_kcal"),
                }

                chunk_data = {
                    "chunk_id": child_id,
                    "parent_id": parent_id,
                    "text": text_str,
                    "metadata": chunk_meta,
                }
                chunks.append(chunk_data)

        self.chunks = chunks
        logger.info(f"分块完成！共生成 {len(chunks)} 个子块")
        return chunks

    def validate_data(self) -> bool:
        """数据完整性校验与统计分析"""
        logger.info("开始进行数据完整性校验...")

        if not self.documents or not self.chunks:
            logger.error("❌ 校验失败：文档或子块为空！")
            return False

        # 1. 强校验：字段检查与去重
        chunk_ids = set()
        empty_chunks = 0
        missing_parent = 0

        for c in self.chunks:
            if not c.get("chunk_id") or not c.get("text"):
                empty_chunks += 1
            if c.get("parent_id") not in self.parent_child_map.values():
                missing_parent += 1

            cid = c.get("chunk_id")
            if cid in chunk_ids:
                logger.error(f"❌ 校验失败：发现重复的 chunk_id -> {cid}")
                return False
            chunk_ids.add(cid)

        if empty_chunks > 0:
            logger.error(f"❌ 校验失败：发现 {empty_chunks} 个空块或字段缺失！")
            return False

        # 2. 软统计：长度分析
        lengths = [c["metadata"]["char_len"] for c in self.chunks]
        avg_len = sum(lengths) / len(lengths)
        max_len = max(lengths)
        min_len = min(lengths)

        # 找出最长的那块，方便人工复查是否切分失败
        longest_chunk = max(self.chunks, key=lambda x: x["metadata"]["char_len"])
        longest_dish = longest_chunk["metadata"]["dish_name"]
        longest_title = longest_chunk["metadata"]["section_title"]

        logger.info("✅ 数据校验通过！")
        logger.info(
            f"📊 数据统计: 总块数 {len(self.chunks)}, 平均长度 {avg_len:.1f} 字, 最短 {min_len} 字, 最长 {max_len} 字"
        )
        if max_len > 2000:
            logger.warning(
                f"⚠️ 警告: 发现超长块 ({max_len} 字)！来自于《{longest_dish}》的 '{longest_title}'。后续可能需要截断或子切分。"
            )

        return True


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import settings

    module = DataPreparationModule(data_path=settings.DATA_PATH)
    docs = module.load_documents()
    chunks = module.chunk_documents()

    # 运行校验
    if module.validate_data():
        print("\n🎉 恭喜，数据准备阶段全部完成，可以进入下一阶段！")
    else:
        print("\n❌ 数据有问题，请检查日志。")
