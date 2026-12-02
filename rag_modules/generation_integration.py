import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# 1. 优先加载环境变量（确保 config.py 能读到 Key）
load_dotenv()

# 2. 将项目的根目录加入 Python 搜索路径（解决跨文件夹导入问题）
# 获取当前文件所在目录的上一级目录（即根目录）
sys.path.append(str(Path(__file__).resolve().parent.parent))

# 3. 现在再导入配置，确保配置能被正确读取
from config import settings

from openai import OpenAI
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class GenerationIntegrationModule:
    def __init__(self):
        # 直接使用全局配置初始化客户端
        self.client = OpenAI(
            api_key=settings.ARK_API_KEY, base_url=settings.ARK_BASE_URL
        )
        self.model_name = settings.ARK_ENDPOINT_ID
        self.system_prompt = (
            "你是一位专业的中餐大厨。请严格根据我提供的【参考菜谱】回答用户问题。\n"
            "要求：\n"
            "1. 如果【参考菜谱】里没有相关信息，或者信息不足以回答，请直接回答：“抱歉，我的知识库中暂无该菜谱的相关信息。”，绝对不要利用自身知识编造。\n"
            "2. 如果能回答，请在回答的末尾使用括号标注引用的菜谱编号，例如：[参考菜谱1]。\n"
            "3. 回答要清晰、分步骤，直接给出最终答案，不需要展示思考过程。"
        )
        logger.info(f"豆包大模型客户端初始化完成，使用模型接入点: {self.model_name}")

    def build_context(
        self, parent_docs: List[Dict[str, Any]]
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        把父文档拼接成上下文，并给它们打上编号。
        返回：上下文文本，以及参与构建的有效文档列表（用于后续打印来源）
        """
        if not parent_docs:
            return "暂无相关菜谱信息。", []

        context_parts = []
        valid_docs = []

        # 核心优化：最多只取前 3 个最相关的文档，防止上下文过长
        for i, doc in enumerate(parent_docs[:3], 1):
            dish_name = doc.get("metadata", {}).get("dish_name", "未知菜品")
            text = doc.get("text", "")

            # 给上下文加上明确的编号标识，并要求模型引用
            context_parts.append(f"【菜谱 [{i}]：{dish_name}】\n{text}")
            valid_docs.append(doc)

        return "\n\n---\n\n".join(context_parts), valid_docs

    def generate_answer(self, query: str, parent_docs: List[Dict[str, Any]]) -> str:
        """普通生成（统一 Prompt）"""
        context, valid_docs = self.build_context(parent_docs)

        if not valid_docs:
            return "抱歉，我的知识库中暂无该菜谱的相关信息。"

        logger.info("正在请求豆包大模型生成回答...")

        user_prompt = f"用户问题：{query}\n\n【参考菜谱】：\n{context}"

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=2048,
                timeout=30,  # 增加超时控制
            )
            answer = response.choices[0].message.content
            if not answer:
                return "抱歉，生成回答时未获得有效内容，请稍后重试。"
            return answer
        except Exception as e:
            logger.error(f"调用豆包 API 失败: {e}")
            return (
                "抱歉，生成回答时出现网络或服务异常，请稍后再试。"  # 不给用户看底层报错
            )

    def generate_answer_stream(self, query: str, parent_docs: List[Dict[str, Any]]):
        """流式生成（统一 Prompt）"""
        context, valid_docs = self.build_context(parent_docs)

        if not valid_docs:
            yield "抱歉，我的知识库中暂无该菜谱的相关信息。"
            return

        logger.info("正在请求大模型流式生成回答...")
        user_prompt = f"用户问题：{query}\n\n【参考菜谱】：\n{context}"

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1500,
                stream=True,
                timeout=30,
            )
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"调用大模型流式 API 失败: {e}")
            yield "\n[抱歉，生成回答时出现网络异常，请稍后再试。]"


if __name__ == "__main__":
    # 配置一下日志，这样才能在终端看到 logger.info 打印的信息
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # 伪造一份父文档
    fake_parent_docs = [
        {
            "parent_id": "p1",
            "text": "西红柿炒鸡蛋：\n食材：西红柿2个，鸡蛋3个。\n步骤：1. 打散鸡蛋。2. 热锅烧油。3. 炒熟出锅。",
            "metadata": {"dish_name": "西红柿炒鸡蛋"},
        }
    ]

    print("开始测试...")
    gen_module = GenerationIntegrationModule()
    answer = gen_module.generate_answer("西红柿炒鸡蛋怎么做？", fake_parent_docs)

    print("\n🤖 大模型回答：")
    print(answer)
