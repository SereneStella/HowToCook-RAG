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
        logger.info(f"豆包大模型客户端初始化完成，使用模型接入点: {self.model_name}")

    def build_context(self, parent_docs: List[Dict[str, Any]]) -> str:
        """把父文档拼接成一段大模型能看懂的上下文"""
        if not parent_docs:
            return "暂无相关菜谱信息。"

        context_parts = []
        for i, doc in enumerate(parent_docs, 1):
            dish_name = doc.get("metadata", {}).get("dish_name", "未知菜品")
            text = doc.get("text", "")
            context_parts.append(f"【菜谱 {i}: {dish_name}】\n{text[:1500]}")

        return "\n\n---\n\n".join(context_parts)

    def generate_answer(self, query: str, parent_docs: List[Dict[str, Any]]) -> str:
        """核心方法：调用大模型生成回答"""
        logger.info("正在请求豆包大模型生成回答...")

        context = self.build_context(parent_docs)

        system_prompt = "你是一位专业的中餐大厨，请严格根据我提供的【参考菜谱】回答用户问题。如果参考菜谱里没有相关信息，请诚实地回答不知道，不要自己编造。回答要清晰、分步骤。直接给出最终答案，不需要展示你的思考过程。"

        user_prompt = f"""
用户问题：{query}

【参考菜谱】：
{context}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=2048,
            )

            answer = response.choices[0].message.content
            logger.info("大模型回答生成完毕")

            if not answer:
                return (
                    "抱歉，大模型思考时间过长被截断了，请尝试把 max_tokens 调得更大。"
                )

            return answer

        except Exception as e:
            logger.error(f"调用豆包 API 失败: {e}")
            return f"抱歉，生成回答时出现错误，报错信息：{e}"

    def generate_answer_stream(self, query: str, parent_docs: List[Dict[str, Any]]):
        """核心方法：流式调用大模型生成回答"""
        logger.info("正在请求大模型流式生成回答...")

        context = self.build_context(parent_docs)

        system_prompt = "你是一位专业的中餐大厨。请【严格且仅限】根据我提供的【参考菜谱】回答用户问题。如果参考菜谱里没有相关信息，或者信息不足以回答问题，请务必直接回答：'抱歉，我的知识库中暂无该菜谱的相关信息'。绝对不要利用你自身的知识进行编造！"
        user_prompt = f"""
用户问题：{query}

【参考菜谱】：
{context}
"""

        try:
            # 注意这里加了 stream=True
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
                stream=True,  # <--- 开启流式
            )

            # 遍历返回的每一个数据块
            for chunk in response:
                # 提取增量文本（delta.content）
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    yield content  # <--- 使用 yield，每次吐出一个字/词

        except Exception as e:
            logger.error(f"调用大模型流式 API 失败: {e}")
            yield f"\n[抱歉，生成回答时出现错误: {e}]"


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
