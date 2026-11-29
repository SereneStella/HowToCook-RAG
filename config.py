# config.py
import os
from pathlib import Path

# 1. 获取当前文件的绝对路径的父目录，也就是你的项目根目录
BASE_DIR = Path(__file__).resolve().parent

class Config:
    # ================= 路径配置 =================
    # 【注意】这里的 "dishes" 必须和你的实际文件夹名字一模一样！
    # 如果你解压出来叫 "cook"，你就改成 "cook"
    DATA_PATH = str(BASE_DIR / "data" / "cook")
    
    # 向量索引保存的文件夹路径（一会建库会自动生成）
    INDEX_SAVE_PATH = str(BASE_DIR / "vector_index")

    # ================= 模型配置 =================
    # 本地免费的向量化模型
    EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
    
    # ================= 豆包大模型配置 (适配你当前的 Key) =================
    # 从 .env 或者系统环境变量里读取（确保你 .env 里面填的是这两个名字）
    ARK_API_KEY = os.getenv("ARK_API_KEY", "")
    ARK_ENDPOINT_ID = os.getenv("ARK_ENDPOINT_ID", "")
    
    # 火山引擎的固定接口地址
    ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

    # ================= 检索与生成配置 =================
    # 检索返回的文档块数量
    TOP_K = 3

# 实例化一个全局配置对象，方便其他文件直接 import
settings = Config()