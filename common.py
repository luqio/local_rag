import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from sentence_transformers import SentenceTransformer

# --- 1. 全局配置常量 ---

# Qdrant 配置
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
COLLECTION_NAME = "docs"
VECTOR_DIMENSION = 768  # 必须与模型输出维度一致

# 模型配置
EMBEDDING_MODEL_NAME = "shibing624/text2vec-base-chinese"

# DeepSeek 配置
DEEPSEEK_API_KEY = "sk-4f91aee578344fb3800ac0398a8d01fa"
DEEPSEEK_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# --- 2. 通用资源加载器 ---

def get_qdrant_client() -> QdrantClient:
    """获取 Qdrant 客户端实例"""
    return QdrantClient(QDRANT_HOST, port=QDRANT_PORT)

def ensure_collection_exists(client: QdrantClient):
    """确保集合存在，如果不存在则创建"""
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIMENSION, distance=Distance.COSINE),
        )
        print(f"Qdrant集合 '{COLLECTION_NAME}' 创建成功。")
    else:
        print(f"Qdrant集合 '{COLLECTION_NAME}' 已存在。")

# --- 3. 模型单例管理 ---
# 使用简单的缓存机制避免重复加载
_model_instance: SentenceTransformer | None = None

def load_embedding_model() -> SentenceTransformer:
    """加载或获取已加载的 SentenceTransformer 模型 (单例模式)"""
    global _model_instance
    if _model_instance is None:
        print(f"正在加载向量模型: {EMBEDDING_MODEL_NAME}...")
        try:
            _model_instance = SentenceTransformer(EMBEDDING_MODEL_NAME)
            print("向量模型加载成功。")
        except Exception as e:
            print(f"向量模型加载失败: {e}")
            raise e
    return _model_instance

def get_text_embedding(text: str) -> list[float]:
    """生成文本向量的通用函数"""
    model = load_embedding_model()
    # encode 返回 numpy array，转为 list 以存入数据库
    return model.encode(text).tolist()