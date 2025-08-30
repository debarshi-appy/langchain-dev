from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Qdrant
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http import models
from crawl import crawl_website
from dotenv import load_dotenv
import os
import requests
from bs4 import BeautifulSoup

load_dotenv()

QDRANT_URL      = os.getenv("QDRANT_URL")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
USER_ID         = "user_1001"

# ---- STEP 1: Crawl pages ----
all_urls = crawl_website("https://appycodes.dev", max_pages=30)


# ---- STEP 2: Fetch text content ----
texts = []
for url in all_urls:
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            if text:
                texts.append(text)
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")

print(f"Extracted text from {len(texts)} pages")



# ---- STEP 3: Split text into chunks ----
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=400)
all_chunks = []
for txt in texts:
    chunks = splitter.split_text(txt)
    all_chunks.extend(chunks)

print(f"Created {len(all_chunks)} text chunks")




# ---- STEP 4: Setup Qdrant client ----
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


# Create collection if not exists
existing_collections = [c.name for c in client.get_collections().collections]
if COLLECTION_NAME not in existing_collections:
    print(f"Creating collection '{COLLECTION_NAME}'...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=3072,  # matches text-embedding-3-large
            distance=models.Distance.COSINE
        ),
    )

# Ensure user_id is indexed for filtering
try:
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="user_id",
        field_schema=models.PayloadSchemaType.KEYWORD
    )
except Exception as e:
    print("Payload index may already exist:", e)




# ---- STEP 5: Setup embeddings ----
embed_model = OpenAIEmbeddings(model="text-embedding-3-large")  # 3072-dim


# ---- STEP 6: Insert chunks into Qdrant ----

vectorstore = Qdrant.from_texts(
    texts=all_chunks,
    embedding=embed_model,           # <- this must be singular
    metadatas=[{"user_id": USER_ID} for _ in all_chunks],
    collection_name=COLLECTION_NAME,
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    prefer_grpc=True
)

print(f"✅ Stored {len(all_chunks)} chunks in Qdrant for user {USER_ID}")

retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

# Perform a test query
results = retriever.get_relevant_documents("SEO optimization")
for idx, doc in enumerate(results):
    print(f"Result {idx+1}:")
    print("Metadata:", doc.metadata)
    print("Content snippet:", doc.page_content[:200])