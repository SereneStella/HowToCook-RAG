import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 加载 .env 文件中的环境变量
load_dotenv()

# 初始化大模型
# 注意：如果你用 Kimi，base_url 是 "https://api.moonshot.cn/v1"，model 是 "moonshot-v1-8k"
llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",
    temperature=0.1,
)

# 测试调用
print("正在连接大模型...")
try:
    response = llm.invoke("你好，请用一句话介绍你自己。")
    print("大模型回复：")
    print(response.content)
except Exception as e:
    print(f"连接失败，报错信息：{e}")
