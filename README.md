# 🍽️ HowToCook-RAG: 基于混合检索的中式菜谱智能问答系统

基于开源的 [HowToCook](https://github.com/Anduin2017/HowToCook) 菜谱数据构建的端到端 RAG（检索增强生成）系统。

本项目坚持**不依赖 LangChain 等高级黑盒框架**，从底层手写数据清洗、结构分块、Embedding 向量化、FAISS 建库、BM25 稀疏检索、RRF 混合融合、父子文档映射以及大模型 API 接入，旨在以最透明、最贴近工程落地的代码，打造一个低幻觉、支持无证据拒答的专业烹饪助手。

## 🚀 核心特性 (Core Features)

*   **混合检索架构 (Hybrid Retrieval)**：原生实现 FAISS 向量检索（语义匹配） + 基于 Jieba 分词的 BM25 稀疏检索（精确匹配），有效覆盖长尾生僻词与同义词。
*   **手撕 RRF 融合算法 (Reciprocal Rank Fusion)**：原生实现 RRF 算法，解决向量检索与 BM25 检索得分不可比的问题，按排名融合结果，精准重排。
*   **父子文档映射 (Parent-Child Mapping)**：实现“小块精准检索，大块完整生成”。子块用于精确向量匹配，检索命中后顺藤摸瓜回填完整的父文档，极大节省了上下文 Token 并保证了大模型的信息完整性。
*   **工业级数据一致性**：利用 MD5 生成确定性的文档 ID 与块 ID。持久化索引时，同步保存 `chunks.jsonl` 与 `index_meta.json`，并在加载时进行数量、维度、模型版本的严格校验，杜绝“索引与文本错位”的灾难。
*   **防幻觉与来源溯源 (Anti-Hallucination & Citation)**：Prompt 强约束，大模型严格基于检索上下文回答；强制分配 `[1]`、`[2]` 引用编号；若无证据支持，模型将直接拒答。

---

## 📊 检索效果评估 (Evaluation)

本项目构建了包含 23 个真实场景问题的测试集（`evaluation_set.json`，涵盖单点事实、多菜谱对比、食材替换及无答案拒答），对比了三种检索策略的 Top-3 表现：

| 检索策略 | Recall@3 (召回率) | MRR (平均倒数排名) |
| :--- | :--- | :--- |
| **仅向量检索 (BGE)** | **94.12%** | **0.9265** |
| 仅 BM25 检索 | 88.24% | 0.7961 |
| 混合检索 (RRF融合) | 94.12% | 0.8137 |

*💡 **评估洞察**：评估显示，本地 `bge-small` 模型对中文短文本语义匹配极强，单纯向量检索已具备极高命中率。引入 BM25 后进行 RRF 融合，Recall 保持稳定，但由于 BM25 的排名噪声，导致 MRR 轻微下降。未来计划引入 Cross-Encoder 进行二次 Rerank 优化。*

---

## 🏗️ 系统架构 (Architecture)

系统分为**离线索引构建**与**在线问答**两条核心数据流：

```text
[离线阶段 - 数据构建与持久化]
Markdown 菜谱数据
   │
   ├─► DataPreparationModule ── 元数据提取 / 文本清洗 / 结构分块 / 稳定 MD5 ID
   │
   └─► IndexConstructionModule ── BGE 向量化 ── FAISS 向量索引
                                └─ 持久化: faiss_index.bin + chunks.jsonl + index_meta.json

[在线阶段 - 问答流程]
用户提问 (Query)
   │
   ▼
RetrievalOptimizationModule
   ├── 向量检索 (Top-K)
   ├── BM25 检索 (Top-K)
   └── RRF 融合 ── 选出最佳子块 (包含 debug 排名信息)
   │
   ▼
父文档映射去重与排序 (按命中次数 / RRF得分)
   │
   ▼
GenerationIntegrationModule ── 上下文截断 / 统一 Prompt ── 豆包 API
   │
   ▼
流式输出回答 (Streaming) + 来源引用映射
📂 项目结构 (Project Structure)
text
HowToCook-RAG/
├── data/cook/                  # 菜谱 Markdown 数据源 (自行下载)
├── vector_index/               # 本地索引缓存目录 (自动生成)
├── rag_modules/
│   ├── data_preparation.py     # 数据加载、清洗、分块与校验
│   ├── index_construction.py   # BGE 向量化与 FAISS 索引持久化
│   ├── retrieval_optimization.py # 向量/BM25 检索与 RRF 融合
│   └── generation_integration.py # 大模型调用与 Prompt 构造
├── evaluate.py                 # 自动化检索评估脚本
├── evaluation_set.json         # 23 题人工标注评估集
├── config.py                   # 全局配置管理
├── main.py                     # 交互式主程序入口
├── requirements.txt            # 依赖清单
└── .env.example                # 环境变量示例
⚙️ 快速开始 (Quick Start)
1. 准备环境
推荐使用 Conda 创建 Python 3.11 环境：

bash
conda create -n cook-rag python=3.11 -y
conda activate cook-rag
pip install -r requirements.txt
(注意：如果遇到 HuggingFace 模型下载超时，请设置国内镜像：$env:HF_ENDPOINT="https://hf-mirror.com")

2. 数据准备
将菜谱 Markdown 数据存放在 data/cook/ 目录下（支持多级分类目录）。

3. 配置环境变量
在根目录创建 .env 文件（参考 .env.example），填入大模型 API Key：

env
ARK_API_KEY=你的_API_Key
ARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
ARK_ENDPOINT_ID=你的模型接入点ID
4. 运行与评估
bash
# 启动 RAG 问答系统 (首次运行会建库，之后自动秒加载本地索引)
python main.py

# 运行检索效果评估脚本 (输出 Recall@3 与 MRR)
python evaluate.py
🔮 未来展望 (Roadmap)
增量索引 (Incremental Indexing)：目前采用全量重建方式，未来计划支持单独插入/删除单篇菜谱。

Rerank 重排机制：引入 Cross-Encoder 模型，对混合检索的 Top-10 结果进行二次精排，解决 RRF 融合中 BM25 噪声导致的 MRR 下降问题。

RAGAS 自动化评估：引入 RAGAS 框架，对大模型生成的 Faithfulness（忠实度）和 Answer Relevance（回答相关性）进行量化评测。

增加前端 Streamlit 界面。

📝 参考与致谢
数据来源：Anduin2017/HowToCook

灵感来源：Datawhale All-in-RAG