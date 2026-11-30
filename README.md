# 🍽️ HowToCook-RAG: 从零手写的中式菜谱智能问答系统

基于开源的 [HowToCook](https://github.com/Anduin2017/HowToCook) 菜谱数据构建的端到端 RAG（检索增强生成）系统。本项目坚持**不依赖 LangChain 等高级黑盒框架**，从底层手写所有核心算法，旨在彻底打通大模型应用落地的全链路，并逐步向工业级 GraphRAG 架构演进。

## 💡 项目初衷
在探索 RAG 技术时，发现大多数教程偏向于“调包”，导致系统一旦出现检索不准或 Token 浪费，开发者便无从下手。
本项目决定从零开始，手写实现数据加载、结构分块、Embedding、向量检索、BM25、RRF 融合与父文档映射。旨在以最透明的代码，打造一个极低幻觉、支持拒答、且具备复杂推理能力的专业烹饪助手。

## 🚀 版本演进与核心特性 (Version Iteration & Features)

本项目经历了从“单体底层手写”到“工业级图检索架构”的演进过程：

### 🟢 V1 基础版 (已完成)
*   **纯手写混合检索 (Hybrid Retrieval)**：原生实现 FAISS 向量检索 + 基于 Jieba 分词的 BM25 稀疏检索，拒绝框架封装。
*   **手撕 RRF 融合算法**：原生实现 Reciprocal Rank Fusion 算法，解决向量检索与 BM25 检索得分不可比的问题，精准重排。
*   **父子文档映射 (Parent-Child Mapping)**：实现“小块精准检索，大块完整生成”。利用 MD5 生成确定性 ID，在检索到子块后，顺藤摸瓜回填完整的父文档并去重，极大地节省了 Token。
*   **意图路由与防幻觉 (Router & Anti-Hallucination)**：前置路由拦截非烹饪问题（如“如何制造原子弹”）直接秒拒；Prompt 强约束，大模型严格基于检索上下文回答，无证据坚决拒答。
*   **极致工程化体验**：支持流式输出（Streaming）逐字打印；本地索引缓存机制，二次启动秒开。

### 🔵 V2 进阶版 (开发中)
*   **🕸️ 真正的 GraphRAG 检索**：引入 Neo4j 知识图谱，将菜谱抽取为 `Recipe`、`Ingredient` 实体。利用图遍历多跳查询，解决复杂关系推理问题。
*   **🧠 智能查询路由 (Query Router)**：利用 LLM 进行意图与复杂度分析，自动将简单问题路由至向量库，复杂问题路由至图数据库。
*   **🗄️ 分布式向量库 Milvus**：替代本地 FAISS，支持千万级向量数据的毫秒级检索与标量过滤。
*   **双层混合检索**：结合“实体级”和“主题级”进行双路召回，并加入精细化的中文停用词过滤。

## 🏗️ 系统架构 (Architecture)

系统分为**离线索引构建**与**在线问答**两条核心数据流：

```text
[离线阶段 - 数据构建]
Markdown 菜谱数据
   │
   ├─► DataPreparationModule ── 解析标题 / 正则分块 / 建立父子 ID 映射
   │
   ├─► IndexConstructionModule ── BGE 向量化 ── FAISS 向量索引 (V1)
   │                            └─ Milvus 向量库 (V2)
   │
   └─► GraphIndexing ── 实体/关系抽取 ── Neo4j 图数据库 (V2)

[在线阶段 - 问答流程]
用户提问 (Query)
   │
   ▼
极简查询路由 / LLM智能路由 (Router)
   ├── 拦截非烹饪问题 -> 直接拒答 (V1)
   └── 复杂度分流 ──► 传统混合检索 (V1) / GraphRAG 图谱检索 (V2)
   │
   ▼
RetrievalOptimizationModule
   ├── 向量检索 (Top-K)
   ├── BM25 检索 (Top-K)
   └── RRF 融合 ── 选出最佳子块
   │
   ▼
父文档映射去重 (Parent Document Mapping)
   │
   ▼
GenerationIntegrationModule ── Prompt 构建 ── 大模型 API
   │
   ▼
流式输出回答 (Streaming) + 打印参考来源
🛠️ 技术栈 (Tech Stack)
语言: Python 3.11

向量模型: BAAI/bge-small-zh-v1.5 (Sentence-Transformers)

向量数据库: faiss-cpu (V1) / Milvus (V2)

稀疏检索: rank_bm25 + jieba

图数据库: Neo4j (V2)

大模型 API: 豆包 (火山引擎 Ark) / Kimi / DeepSeek (兼容 OpenAI SDK)

工程化: python-dotenv, logging

📂 项目结构 (Project Structure)
text
HowToCook-RAG/
├── data/cook/                  # 菜谱 Markdown 数据 (自行下载)
├── vector_index/               # FAISS 本地索引缓存 (自动生成)
├── rag_modules/
│   ├── data_preparation.py     # 数据加载与结构分块
│   ├── index_construction.py   # BGE 向量化与 FAISS 建库
│   ├── retrieval_optimization.py # 混合检索与 RRF 融合
│   ├── generation_integration.py # 流式生成与 Prompt 构造
│   ├── milvus_index_construction.py # [V2] Milvus 建库
│   ├── graph_indexing.py       # [V2] Neo4j 图构建
│   ├── graph_rag_retrieval.py  # [V2] 图检索
│   └── query_router.py         # [V2] LLM 智能路由
├── config.py                   # 全局配置管理
├── main.py                     # 主程序入口
├── requirements.txt            # 依赖清单
└── .env.example                # 环境变量示例
⚙️ 快速开始 (Quick Start)
1. 准备环境
bash
# 推荐使用 Conda 创建 Python 3.11 环境
conda create -n cook-rag python=3.11 -y
conda activate cook-rag

# 安装依赖 (V1)
pip install -r requirements.txt
2. 数据准备
将菜谱数据存放在 data/cook/ 目录下（支持多级目录结构）。请确保在 .gitignore 中忽略了庞大的数据文件夹。

3. 配置环境变量
在根目录创建 .env 文件（参考 .env.example），填入你的大模型 API Key：

env
ARK_API_KEY=你的_API_Key
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_ENDPOINT_ID=你的模型接入点ID
4. 运行 V1 系统
bash
python main.py
(首次运行会进行数据分块和向量化建库，约需几十秒；之后启动将自动加载本地索引，秒开)

(可选) 5. 运行 V2 进阶版
需要本地安装 Docker，并启动 Neo4j 与 Milvus 容器：

bash
docker-compose up -d
🔮 未来展望 (Roadmap)
☑ V1: 纯手写混合检索与极简路由拦截
□ V2: 引入图谱与 Milvus 的架构重构
□ 引入 RAGAS 评估框架，量化检索准确率
□ 增加前端 Streamlit 界面
📝 参考与致谢
数据来源：Anduin2017/HowToCook

灵感来源：Datawhale All-in-RAG