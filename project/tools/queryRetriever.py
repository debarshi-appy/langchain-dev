from langchain.tools import StructuredTool
from pydantic.v1 import BaseModel
from qdrant_client import QdrantClient
from retriever import get_user_retriever  # updated to LangChain version
from dotenv import load_dotenv
import os

load_dotenv()

QDRANT_URL      = os.getenv("QDRANT_URL")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
USER_ID         = "user_1001"

# Initialize Qdrant client
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# ✅ Get LangChain-compatible retriever (with user_id filter)
lc_retriever = get_user_retriever(USER_ID, COLLECTION_NAME, client)

# Function to query documents using the retriever
def user_qa_tool(query: str):
    print("Tools Called")
    docs = lc_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return context


# Argument schema for structured tool
class ArgSchema(BaseModel):
    query: str


# Create the LangChain tool
website_query_tool = StructuredTool.from_function(
    name="WebsiteQA",
    description="Use this tool to answer ANY user question based on ingested website docs. Always call this tool first before saying you don't know.",
    func=user_qa_tool,
    args_schema=ArgSchema  # structured input
)
