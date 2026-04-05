import os
import json
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever  # ←←← 这里改成这个
from langchain_community.chat_models import ChatZhipuAI
from langchain_core.documents import Document


class YearbookNavigator:
    def __init__(self, api_key, index_dir, corpus_path):
        """
        初始化数据导航器。加载向量库、原始语料以及大模型。
        """
        self.api_key = api_key

        # 1. 加载大语言模型 (负责意图识别与最终输出)
        self.llm = ChatZhipuAI(model="glm-4", api_key=api_key, temperature=0.1)#一般为0

        # 2. 加载 BGE 向量模型与 FAISS 索引
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-large-zh-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = FAISS.load_local(
            index_dir, embeddings, allow_dangerous_deserialization=True
        )

        # 3. 加载原始 JSON 语料，用于动态构建 BM25 稀疏检索器
        with open(corpus_path, 'r', encoding='utf-8') as f:
            self.raw_corpus = json.load(f)

    def _detect_category(self, query):
        """
        步骤一：意图识别 (方法A - 宏观圈地)
        让大模型判断该问题属于哪个分类文件夹。
        """
        # 提取语料中所有的类别集合
        categories = list(set([
            item["file_path"].split(os.sep)[0] if os.sep in item["file_path"] else item["file_path"].split('/')[0]
            for item in self.raw_corpus
        ]))

        prompt = f"""
        你是一个数据分类专家。请根据用户的查询，判断所需数据最可能属于以下哪个宏观文件夹目录。
        候选目录集合: {categories}

        用户查询: {query}

        请直接输出最匹配的一个目录名称（例如直接输出 02），不要输出任何其他解释。如果完全无法判断，请输出 ALL。
        """
        category = self.llm.invoke(prompt).content.strip()

        # 校验模型输出是否合法
        if category in categories:
            return category
        return "ALL"

    def _hybrid_search(self, query, category, k=3):
        """
        步骤二：混合检索 (方法B - 精确搜寻)
        结合 FAISS 稠密向量与 BM25 稀疏关键字。BM25 是一种基于词频（TF-IDF 变种）的稀疏检索算法，它不依赖大模型的 Embedding，而是直接在文本字面上匹配
        """
        # 1. 配置 FAISS 检索器（带元数据过滤）
        if category != "ALL":
            faiss_retriever = self.vector_store.as_retriever(         #as_retriever()将静态的 FAISS 向量库转化为动态检索引擎的接口
                search_kwargs={"k": k, "filter": {"category": category}}
            )
            # 过滤 BM25 所需的候选文档
            filtered_docs = [
                Document(page_content=item["fingerprint"], metadata={"source": item["file_name"]})
                for item in self.raw_corpus if item["file_path"].startswith(category)
            ]
        else:
            faiss_retriever = self.vector_store.as_retriever(search_kwargs={"k": k})
            filtered_docs = [
                Document(page_content=item["fingerprint"], metadata={"source": item["file_name"]})
                for item in self.raw_corpus
            ]

        # 2. 动态构建 BM25 检索器
        if not filtered_docs:
            return []

        bm25_retriever = BM25Retriever.from_documents(filtered_docs)
        bm25_retriever.k = k

        # 3. 组合为混合检索器 (权重可调，目前设为 0.5 : 0.5)
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, faiss_retriever], weights=[0.5, 0.5]
        )

        return ensemble_retriever.invoke(query)

    def navigate(self, query):
        """
        步骤三：综合导航输出
        整合检索结果，生成人类可读的导航建议。
        """
        print(f"正在分析用户问题: {query}")

        # 1. 意图探测
        target_category = self._detect_category(query)
        print(f"模型判定宏观分类为: {target_category}")

        # 2. 混合检索召回
        docs = self._hybrid_search(query, target_category, k=3)

        if not docs:
            return "未能在这个分类下找到任何高度匹配的统计表，请尝试更换关键词。"

        # 3. 构建大模型上下文
        context_texts = "\n\n".join([f"候选表 {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])

        prompt = f"""
        你是一个统计数据导航员。用户的目标是寻找包含特定数据的 Excel 表格位置，而不是要求你计算出具体数字。

        用户查询: {query}

        以下是通过混合检索系统召回的最相关的候选表格指纹：
        {context_texts}

        回答要求：
        1. 严谨、理性，必须直接告诉用户最应该去打开哪一个文件（指出文件路径）。
        2. 结合候选表的“标题”、“列名”和“维度”，简要解释为什么推荐这张表。
        3. 如果这些表中只有部分数据满足需求，请如实指出。
        4. 不要虚构或猜测具体的数值。
        """

        response = self.llm.invoke(prompt)
        return response.content

# ================= 测试执行区 =================
if __name__ == "__main__":
    # 替换为你实际的智谱 API KEY
    API_KEY = "your_zhipu_api_key"

    # 确保持久化目录和源文件路径正确
    INDEX_DIR = "./faiss_index"
    CORPUS_JSON = "./table_metadata_corpus.json"

    # 初始化导航器
    navigator = YearbookNavigator(api_key=API_KEY, index_dir=INDEX_DIR, corpus_path=CORPUS_JSON)

    # 执行测试查询
    test_question = "2023年广州市的生产总值以及第一产业的增加值在哪张表里？"

    print("\n" + "="*40)
    result = navigator.navigate(test_question)
    print("\n--- 最终导航结果 ---")
    print(result)