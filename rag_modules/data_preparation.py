import os
import logging
from pathlib import Path
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataPreparationModule:
    def __init__(self, data_path: str):
        self.data_path = data_path
        # 我们不用 LangChain 的 Document，就用字典：
        # {"id": "相对路径的MD5", "text": "完整的Markdown内容", "metadata": {...}}
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.parent_child_map: Dict[str, str] = {} # {子块ID: 父块ID}

    def load_documents(self) -> List[Dict[str, Any]]:
        logger.info(f"正在从 {self.data_path} 加载文档...")
        documents = []
        data_path_obj = Path(self.data_path)
        
        # 获取所有 md 文件
        md_files = list(data_path_obj.rglob("*.md"))
        logger.info(f"找到 {len(md_files)} 个 Markdown 文件，开始读取...")
        
        import hashlib
        
        # 遍历每一个文件
        for md_file in md_files:
            try:
                # 1. 读取文本
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 2. 生成唯一 ID
                # 注意：relative_to 需要在循环内部针对当前文件执行
                relative_path = md_file.relative_to(data_path_obj)
                parent_id = hashlib.md5(str(relative_path).encode('utf-8')).hexdigest()
                
                # 3. 存入列表
                documents.append({
                    "parent_id": parent_id,
                    "text": content,
                    "metadata": {
                        "source": str(md_file), 
                        "doc_type": "parent",
                        "file_name": md_file.name # 顺便把文件名存下来，后面提取菜名用
                    }
                })
                
            except Exception as e:
                # 如果某一个文件读取失败，打印错误并跳过，不影响其他文件
                logger.error(f"读取文件 {md_file} 时出错: {e}")
                continue
        
        self.documents = documents
        logger.info(f"成功加载 {len(documents)} 个文档")
        return documents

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
    else:
        print("\n❌ 没有加载到任何文档，请检查路径。")