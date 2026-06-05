import uuid

from qdrant_client.http.models import PointStruct

from common import ensure_collection_exists

sentences = ['云上天爱编程', '云上天6090','一个漂亮女孩']
import common
client = common.get_qdrant_client()
ensure_collection_exists(client)
# points = []

# for sentence in sentences:
#     sentence_embeddings = common.get_text_embedding(sentence)
#     point = PointStruct(
#         id=str(uuid.uuid4()),
#         vector=sentence_embeddings,
#         payload={'text': sentence}
#     )
#     points.append(point)
#     print(sentence_embeddings)
# client.upsert(collection_name=common.COLLECTION_NAME, points=points)

query_vector = common.get_text_embedding('云上天')
search_results = client.query_points(
    collection_name=common.COLLECTION_NAME,
    query=query_vector,
    limit=5
).points
for search_result in search_results:
    print(search_result.payload, "score:", search_result.score)
