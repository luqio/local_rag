from typing import Iterator
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from uvicorn import lifespan

import common

# --- RAG 核心逻辑---

def ask_deepseek_with_rag(question: str) -> Iterator[str]:
    """生成器，执行RAG 并流式返回"""
    # 1.检索（Retrieval）
    client = common.get_qdrant_client()
    try:
        # 使用common 生成向量
        query_vector = common.get_text_embedding(question)

        search_results = client.query_points(
            collection_name=common.COLLECTION_NAME,
            query=query_vector,
            limit=5
        ).points
    except Exception as e:
        yield f"Error: {e}"
        return
    # 提取文本
    context_texts = [hit.payload["text"] for hit in search_results if hit.payload.get("text")]

    if not  context_texts:
        yield "知识库中未找到相关信息"
        return

    context_str = "\n---\n".join(context_texts)

    print(f"Retrieval Context Preview: {context_str[:100]}...")

    # 2. 构建 Prompt
    system_prompt = """
       你是一个专业、贴心且条理清晰的公司行政助理。请基于提供的【参考资料】回答用户问题。

       回答原则：
       1. **结构化展示**：涉及多人名单或数据时，请务必进行**逻辑分组**（例如：按部门归类），避免简单的长列表。
       2. **语气友好**：使用自然、商务且亲切的口吻，在回答开头或结尾可适当添加简短的总结或引导。
       3. **重点突出**：关键信息（如总人数、重要结论）请使用加粗。
       4. **事实红线**：严格基于资料，资料中没有的信息明确告知“未在资料中找到”，严禁编造。

       格式要求：
       - 使用 Markdown 使得排版清晰（利用小标题 #, 列表 -, 加粗 **）。
       """
    user_prompt = f"【参考资料】:\n{context_str}\n\n用户问题:{question}"

    # 3. 调用deepseek 生成（Generation）
    try:
        deepseek_client = OpenAI(
            api_key=common.DEEPSEEK_API_KEY,
            base_url=common.DEEPSEEK_BASE_URL
        )

        stream = deepseek_client.chat.completions.create(
            model="qwen3.5-plus",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1, # RAG 任务通常温度低一点更准确
            stream=True
        )

        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                # ✅ 修复：更安全的取值方式
                if delta and hasattr(delta, 'content') and delta.content:
                    yield delta.content
    except Exception as e:
        print(f"API Error: {e}")
        yield f"大模型服务暂时不可用: {e}"

# print("Deep seek 回答流式输出：")
# for chunk in ask_deepseek_with_rag("你们公司多少人？"):
#     print(chunk, end="", flush= True)
# print("\n--- 流式输出结束 ---")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    print("🚀 服务启动中...")

    # 1. 检测 Qdrant 连接
    try:
        client = common.get_qdrant_client()
        # 检查集合是否存在，不做创建操作（创建应由初始化脚本完成，但这里检查一下更安全）
        if not client.collection_exists(common.COLLECTION_NAME):
            print(f"警告: 集合 {common.COLLECTION_NAME} 不存在，请先运行 init_vector_db.py")
        else:
            print("Qdrant 连接正常。")
    except Exception as e:
        print(f"Qdrant 连接失败: {e}")

    # 2. 预热加载模型 (避免第一次请求时等待)
    try:
        common.load_embedding_model()
    except Exception as e:
        print(f"模型加载失败: {e}")

    yield
    print("🛑 服务正在关闭...")


app = FastAPI(
    title="RAG Service",
    lifespan=lifespan
)

# CORS 设置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    question: str

# --- 接口路由 ---

@app.post("/stream_answer")
async def stream_answer(request: QuestionRequest):
    """流式返回答案"""
    return StreamingResponse(content=ask_deepseek_with_rag(request.question),  media_type="text/plain")