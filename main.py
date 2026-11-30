import logging
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.append(str(Path(__file__).resolve().parent))
from config import settings

from rag_modules.data_preparation import DataPreparationModule
from rag_modules.index_construction import IndexConstructionModule
from rag_modules.retrieval_optimization import RetrievalOptimizationModule
from rag_modules.generation_integration import GenerationIntegrationModule

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def is_culinary_query(query: str) -> bool:
    """极简版查询路由：判断是否属于烹饪领域"""
    # 如果问题里包含“怎么做”、“食材”、“推荐”、“吃”等关键字，我们认为它是做菜问题
    culinary_keywords = [
        "做",
        "炒",
        "煮",
        "炖",
        "食材",
        "菜",
        "吃",
        "饭",
        "面",
        "汤",
        "调味",
        "切",
        "推荐",
        "好吃",
    ]

    # 1. 如果包含明显的无关词汇（可以自己加点，比如"原子弹"、"写代码"），直接拦截
    bad_keywords = ["原子弹", "代码", "政治", "历史", "数学", "物理"]
    for bad in bad_keywords:
        if bad in query:
            return False

    # 2. 如果包含烹饪词汇，就放行
    for word in culinary_keywords:
        if word in query:
            return True

    # 3. 如果都没有，交给后续的大模型去兜底判断（先默认放行）
    return True


def main():

    print("🚀 正在启动做饭 RAG 系统...")

    # 1. 初始化各模块
    data_module = DataPreparationModule(settings.DATA_PATH)
    index_module = IndexConstructionModule(
        settings.EMBEDDING_MODEL_NAME, settings.INDEX_SAVE_PATH
    )
    gen_module = GenerationIntegrationModule()

    # 2. 检查索引是否存在，决定是否重新建库
    index_loaded = index_module.load_index()

    # 我们需要 chunks 列表来初始化检索模块
    if index_loaded:
        logger.info("✅ 成功加载本地已有索引，跳过建库流程。")
        # 注意：为了做 BM25 检索和父子映射，我们依然需要加载原始数据并分块
        # 但是不需要再去搞 Embedding 了！
        data_module.load_documents()
        chunks = data_module.chunk_documents()
    else:
        logger.info("未找到本地索引，开始全量构建知识库...")
        data_module.load_documents()
        chunks = data_module.chunk_documents()
        index_module.build_index(chunks)
        index_module.save_index()

    # 3. 初始化检索模块
    retrieval_module = RetrievalOptimizationModule(
        chunks=chunks,
        vector_index=index_module.index,
        embedding_model=index_module.embeddings,
        parent_documents=data_module.documents,  # 传入父文档列表！
    )

    print("\n✅ 系统准备就绪！(输入 'exit' 退出)")

    # 4. 进入问答死循环
    while True:
        query = input("\n👨‍🍳 你想吃什么/怎么做？: ")
        if query.lower() in ["exit", "quit"]:
            break

        if not query.strip():
            continue
        # 【新增】：查询路由拦截
        if not is_culinary_query(query):
            print(
                "\n🤖 大厨回答：\n抱歉，我是您的专属烹饪助手，只能回答菜谱和烹饪相关的问题哦！"
            )
            print("-" * 50)
            continue  # 直接跳过后面的检索和生成
        # 步骤 A: 混合检索找到子块
        logger.info("🔍 正在检索相关菜谱...")
        retrieved_chunks = retrieval_module.hybrid_search(query, top_k=3)

        if not retrieved_chunks:
            print("🤖 抱歉，没有找到相关菜谱。")
            continue

        # 步骤 B: 父文档映射 (顺藤摸瓜)
        parent_docs = retrieval_module.get_parent_documents(retrieved_chunks)

        # 步骤 C: 流式生成
        print("\n🤖 大厨回答：")
        stream_generator = gen_module.generate_answer_stream(query, parent_docs)

        # 用个变量记录一下大模型是不是在拒答
        full_answer = ""
        for text_chunk in stream_generator:
            full_answer += text_chunk
            print(text_chunk, end="", flush=True)

        # 判断：只有大模型没拒答时，才打印来源
        if "抱歉" not in full_answer and "暂无" not in full_answer:
            print("\n\n📚 参考来源：")
            for doc in parent_docs:
                source = doc.get("metadata", {}).get("file_name", "未知文件")
                print(f"- {source}")

        print("\n" + "-" * 50)


if __name__ == "__main__":
    main()
