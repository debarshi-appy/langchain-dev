from dotenv import load_dotenv
import os
from transform import transform_woocommerce_to_documents
import json

from qdrant_client import QdrantClient
from qdrant_client.http import models
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.openai import OpenAIEmbedding

# Load environment variables
load_dotenv()

QDRANT_URL      = os.getenv("QDRANT_URL")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
USER_ID         = "user_1001"

# Read the mock product JSON file
with open("mock.json", "r", encoding="utf-8") as file:
    products = json.load(file)

# Handle both single and multiple products
if isinstance(products, dict):
    products = [products]

# Transform all products into LlamaIndex Document objects
all_documents = []
for product in products:
    product_documents = transform_woocommerce_to_documents(product)
    all_documents.extend(product_documents)

print(f"\n📄 Total documents to insert: {len(all_documents)}")

# Qdrant setup
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, check_compatibility=False)

# Verify connection
try:
    res = qdrant_client.get_collections()
    print("✅ Connected to Qdrant!")
    print("Collections:", [c.name for c in res.collections])
except Exception as e:
    print("❌ Connection failed:", e)
    exit(1)

# Create collection if not exists
existing_collections = [c.name for c in qdrant_client.get_collections().collections]
if COLLECTION_NAME not in existing_collections:
    print(f"🧩 Creating collection '{COLLECTION_NAME}'...")
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=3072,  # matches text-embedding-3-large
            distance=models.Distance.COSINE
        ),
    )

# Ensure user_id is indexed for filtering
try:
    qdrant_client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="user_id",
        field_schema=models.PayloadSchemaType.KEYWORD
    )
except Exception as e:
    print("ℹ️ Payload index may already exist:", e)

# Setup vector store
vector_store = QdrantVectorStore(client=qdrant_client, collection_name=COLLECTION_NAME)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Use LlamaIndex-compatible embedding model
embed_model = OpenAIEmbedding(model="text-embedding-3-large")

# Create and insert documents into Qdrant
print("\n🚀 Inserting documents into Qdrant...")
index = VectorStoreIndex.from_documents(
    all_documents,
    storage_context=storage_context,
    embed_model=embed_model
)

print("✅ Documents inserted successfully!")

# Persist index locally (optional)
index.storage_context.persist(persist_dir="./storage")

# Query engine setup
query_engine = index.as_query_engine(similarity_top_k=5)
res = query_engine.query("Show me a blue hoodie in medium size")

print("\n🔍 Query result:")
print(res)


# 🧪 Verify points were stored
scroll_res = qdrant_client.scroll(collection_name=COLLECTION_NAME, limit=5, with_payload=True)
print(f"🔍 Found {len(scroll_res[0])} points after indexing")
for p in scroll_res[0]:
    print(p.payload)