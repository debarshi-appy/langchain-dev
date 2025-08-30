from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http import models

def get_user_retriever(user_id: str, collection_name: str, client: QdrantClient, top_k=5):
    # Create LangChain embedding model
    embed_model = OpenAIEmbeddings(model="text-embedding-3-large")

    # Create LangChain Qdrant vector store
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embed_model,
    )

    # Create LangChain retriever with filter for this user
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": top_k,
            "filter": models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id)
                    )
                ]
            )
        }
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )

    return retriever
