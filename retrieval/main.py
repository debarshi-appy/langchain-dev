import os
import sqlite3
import shutil
from datetime import datetime
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.pdf import OnlinePDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv

load_dotenv()


# -------------------------
# CONFIG
# -------------------------
PERSIST_DIR = "chroma_store"
DB_PATH = "chat_history.db"
USER_ID = "user123"

# -------------------------
# DB FUNCTIONS
# -------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            role TEXT,
            message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_message(user_id, role, message):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO chat_history (user_id, role, message) VALUES (?, ?, ?)",
              (user_id, role, message))
    conn.commit()
    conn.close()

def get_all_messages(user_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, message FROM chat_history WHERE user_id = ? ORDER BY id", (user_id,))
    rows = c.fetchall()
    conn.close()
    return rows

# -------------------------
# SUMMARIZATION
# -------------------------
def summarize_old_messages(messages, llm, keep_last_n=3):
    if not messages:
        return "", []

    # Split into old and recent
    recent_messages = messages[-keep_last_n:]
    old_messages = messages[:-keep_last_n]

    # Summarize old messages if they exist
    if old_messages:
        old_text = "\n".join(f"{role}: {msg}" for role, msg in old_messages)
        summary_prompt = f"Summarize the following conversation keeping only important facts and relevant context:\n\n{old_text}"
        summary_response = llm.invoke(summary_prompt)
        summary_text = summary_response.content
    else:
        summary_text = ""

    return summary_text, recent_messages

# -------------------------
# INGEST FILE (WIPE & REBUILD VECTOR DB)
# -------------------------
def ingest_file_to_chroma(file_path):
    # Remove old vector DB
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)

    loader = OnlinePDFLoader(file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()
    vectordb = Chroma.from_documents(docs, embedding=embeddings, persist_directory=PERSIST_DIR)
    vectordb.persist()

    print(f"✅ Rebuilt Chroma DB with {len(docs)} chunks.")
    return vectordb

# -------------------------
# CHAT FUNCTION
# -------------------------
def chat_with_retrieval(user_query, vectordb, user_id=USER_ID):
    llm = ChatOpenAI(temperature=0)

    # Summarize old messages + keep recent turns
    history = get_all_messages(user_id)
    summary, recent_messages = summarize_old_messages(history, llm, keep_last_n=3)

    # Format recent messages for prompt
    recent_text = "\n".join(f"{role}: {msg}" for role, msg in recent_messages)

    # Build retrieval chain
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant.\n\n"
        "Summary of older conversation:\n{summary}\n\n"
        "Recent conversation:\n{recent}\n\n"
        "Relevant context from documents:\n{context}\n\n"
        "User question: {input}"
    )

    combine_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    retrieval_chain = create_retrieval_chain(retriever, combine_chain)

    # Run query
    response = retrieval_chain.invoke({
        "input": user_query,
        "summary": summary,
        "recent": recent_text
    })

    # Save this conversation turn
    save_message(user_id, "user", user_query)
    save_message(user_id, "assistant", response["answer"])

    return response["answer"]

# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    init_db()

    # Step 1: Always rebuild Chroma DB fresh
    vectordb = ingest_file_to_chroma("https://globalforgivenessinitiative.com/user/pages/download/Four-Steps-to-Forgiveness-William-Fergus-Martin.pdf")

    # Step 2: Chat loop
    while True:
        user_query = input("\nYou: ")
        if user_query.lower() in ["exit", "quit"]:
            break
        answer = chat_with_retrieval(user_query, vectordb, USER_ID)
        print(f"Assistant: {answer}")