import uuid
import os
from typing import List
from qdrant_client.models import  PointStruct
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 导入公共模块
import common

# --- 本地配置 ---
DOC_PATH = './doc/1.txt' # 确保文件路径正确
DOC_ENCODING = 'utf-8'

def get_file_chunks() -> List[str]:
    """读取文件并使用 LangChain 进行只能切分"""
    if not os.path.exists(DOC_PATH):
        print(f"错误：未找到文档文件于 {DOC_PATH}")
        return []
    try:
        with open(DOC_PATH, "r", encoding=DOC_ENCODING) as f:
            full_text = f.read()
    except Exception as e:
        print(f"读取文件失败: {e}")
        return []
    # 配置切分器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    print(f"正在切分文档...")
    chunks = text_splitter.split_text(full_text)
    print(f"文档已切分为 {len(chunks)} 个片段")
    return chunks


def save_doc_to_qdrant():
    """主流程：读取 -> 向量化 -> 存入 Qdrant"""
    # 1.初始化客户端
    client = common.get_qdrant_client()
    common.ensure_collection_exists(client)

    # 2.获取文档片段
    chunks = get_file_chunks()
    if not chunks:
        return

    # 3.预加载模型（确保在循环前加载）
    common.load_embedding_model()

    points = []
    print('开始向量化处理...')

    for chunk_text in chunks:
        if not chunk_text or len(chunk_text.strip()) < 5:
            continue

        try:
            # 使用 common 中的通用嵌入函数
            vector = common.get_text_embedding(chunk_text)

            point = PointStruct(
                id = str(uuid.uuid4()),
                vector = vector,
                payload={"text": chunk_text}
            )
            points.append(point)
        except Exception as e:
            print(f"片段处理出错：{e}")

    # 4.批量插入
    if points:
        print(f"准备插入 {len(points)}条数据...")
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            try:
                client.upsert(collection_name=common.COLLECTION_NAME, points=batch)
                print(f"-> 已插入第 {i // batch_size + 1} 批（共 {len(batch)}条")
            except Exception as e:
                print(f"插入失败：{e}")
        print("所有数据处理完成")
    else:
        print("没有有效数据可插入。")

if __name__ == "__main__":
    save_doc_to_qdrant()

