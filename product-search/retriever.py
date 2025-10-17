from dotenv import load_dotenv
import os
from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.embeddings.openai import OpenAIEmbedding

# Load .env
load_dotenv()


def get_matched_products(query):
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    COLLECTION_NAME = os.getenv("COLLECTION_NAME")
    USER_ID = "user_1001"

    # Connect to Qdrant
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        check_compatibility=False
    )

    # Attach existing collection
    vector_store = QdrantVectorStore(client=qdrant_client, collection_name=COLLECTION_NAME)

    # Load persisted index (preserves all metadata)
    storage_context = StorageContext.from_defaults(
        persist_dir="./storage",
        vector_store=vector_store
    )

    embed_model = OpenAIEmbedding(model="text-embedding-3-large")
    index = load_index_from_storage(storage_context, embed_model=embed_model)

    # --- Query with metadata filter ---
    query_engine = index.as_query_engine(
        similarity_top_k=5,
        metadata_filters={"user_id": USER_ID}
    )

    res = query_engine.query(query)
    return res


# # Print results
# print("\n🧠 Final Answer:")
# print(res.response)

# print("\n📄 Source Nodes (Full Objects):")
# for node in res.source_nodes:
#     print("=" * 100)
#     print("Text Snippet:", node.node.text[:400], "...")
#     print("Metadata:", node.node.metadata)
#     print("Score:", node.score)

# # Optionally, reconstruct all_documents from source_nodes
# all_documents = [node.node for node in res.source_nodes]
# print(f"\n📂 Retrieved {len(all_documents)} documents for user_id={USER_ID}")
