from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage
from langchain.prompts import MessagesPlaceholder, HumanMessagePromptTemplate, ChatPromptTemplate
import os
from tools.queryRetriever import website_query_tool
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import trim_messages
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

load_dotenv()

QDRANT_URL      = os.getenv("QDRANT_URL")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
USER_ID         = "user_1001"

chat = ChatOpenAI(
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()]
)

prompt = ChatPromptTemplate(
    messages=[
        SystemMessage(content=(
            "Use ONLY this tool to answer any questions about the website data. "
            "Never answer from your own knowledge. "
            "If the user asks anything related to the website, always call WebsiteQA this tool first. "
            "If the tool returns no results, then you may say you don't know."
        )),
        MessagesPlaceholder(variable_name="history"),
        HumanMessagePromptTemplate.from_template("{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ]
)

tools = [website_query_tool]


agent = create_openai_functions_agent(
    llm=chat,
    tools=tools,
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    # verbose=True,
    tools=tools
)

# 6. Memory setup (per-session)
session_store = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]


# 7. Add message trimming (keep recent, trim old)
trimmer = trim_messages(
    max_tokens=500,   # keep conversations short
    strategy="last",  # keep last messages
    token_counter=chat,
    start_on="human"
)



# 8. Wrap with RunnableWithMessageHistory
agent_with_memory = RunnableWithMessageHistory(
    agent_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
    # history_transform=trimmer
)


# === USAGE ===
config = {"configurable": {"session_id": "user123"}}


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    while True:
        user_query = input("\nYou: ")
        if user_query.lower() in ["exit", "quit"]:
            break

        print("Assistant: ", end="", flush=True)
        for event in agent_with_memory.stream(
            {"input": user_query},
            config=config
        ):
            # event looks like {"output": "partial text"} or {"output": "final answer"}
            if event.get("event") == "on_chat_model_stream":
                # stream tokens directly
                token = event["data"]["chunk"].content
                print(token, end="", flush=True)

        print()  # finish line
        # ✅ Trim the actual stored history after each turn
        history = get_session_history("user123")
        history.messages = trimmer.invoke(history.messages)

