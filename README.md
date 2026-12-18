# RAG 检索与生成评测实验（Retrieval Evaluation Lab）

> 面向保险知识库 RAG 系统的离线检索实验与自动化评测仓库：涵盖**评测数据集生成**、**中文分词 BM25 稀疏检索实验**以及基于 **RAGAS (`0.3.x`)** 的四维端到端质量评估。

---

## 核心实验与文件说明

| 文件 | 功能定位 |
| :--- | :--- |
| `generate_data.py` | 基于文档语料构建离线 RAG 评测数据集（生成 `output/dataset.json`） |
| `bm25_search_demo.py` | 基于 `jieba` 中文分词与 `rank-bm25` 的稀疏检索对比实验 |
| `ragas_evaluate.py` | 读取 `output/dataset.json` 执行 `ragas 0.3.3` 批量评测并输出 `output/ragas_evaluation_results.csv` |
| `base.py` | 公共环境配置与通用基础封装 |
| `pyproject.toml` | `uv` 项目配置与依赖声明 |

---

## RAGAS 四维评估指标

在 `ragas_evaluate.py` 中围绕「检索质量」与「生成质量」配置了 4 项核心评估指标：

1. **Faithfulness（忠实度）**：衡量生成回答是否严格基于召回上下文，抑制模型幻觉。
2. **ResponseRelevancy（答案相关性）**：衡量生成回答是否直接、完整地回应了用户问题。
3. **LLMContextPrecisionWithReference（上下文精确率）**：评估检索召回的片段中相关内容占比与排序质量。
4. **LLMContextRecall（上下文召回率）**：对比参考答案检验关键依据是否被完整检索召回。

---

## 技术栈

- **包管理与运行时**：Python >= 3.14、`uv`
- **评测与检索框架**：`ragas==0.3.3`、`langchain`、`langchain-openai`、`rank-bm25`、`jieba`、`rapidfuzz`、`pypdf`、`python-dotenv`

---

## 关联仓库

- [**policy-knowledge**](https://github.com/3247017691/policy-knowledge)：线上 RAG 知识库与 A2A 服务
- [**policy-assistant**](https://github.com/3247017691/policy-assistant)：LangGraph 多智能体保险助手

---

## 快速开始

```bash
# 1. 使用 uv 同步依赖
uv sync

# 2. 在本地 .env 中配置评测所需的模型环境变量（勿提交 .env 到 Git）
# 例如：LLM_MODEL / LLM_API_KEY 等

# 3. 按需运行数据生成、BM25 检索或 RAGAS 评测脚本
uv run python bm25_search_demo.py
uv run python ragas_evaluate.py
```
