import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 加载 .env 里的环境变量
load_dotenv()

print("正在读取环境变量...")
api_key = os.getenv("ARK_API_KEY")
endpoint_id = os.getenv("ARK_ENDPOINT_ID")

if not api_key or not endpoint_id:
    print("❌ 错误：没有找到 ARK_API_KEY 或 ARK_ENDPOINT_ID，请检查 .env 文件！")
else:
    print(f"✅ 成功读取 API Key: {api_key[:5]}***")
    print(f"✅ 成功读取接入点: {endpoint_id}")

    # 初始化豆包大模型 (兼容 OpenAI 格式)
    llm = ChatOpenAI(
        api_key=api_key,
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        model=endpoint_id,
        temperature=0.1,
        max_tokens=2048,
    )

    print("\n正在连接豆包大模型...")
    try:
        # 发送一个简单的测试问题
        response = llm.invoke(
            "你好，请用一句话介绍你自己，并告诉我怎么做西红柿炒鸡蛋。"
        )
        print("\n✅ 连接成功！大模型回复：")
        print("-" * 40)
        print("--- 完整响应对象 ---")
        print(response)
        print("--- 附加元数据 ---")
        print(response.response_metadata)
        print("-" * 40)
    except Exception as e:
        print(f"\n❌ 连接失败，详细报错：{e}")
