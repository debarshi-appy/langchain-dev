from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage
from langchain.prompts import MessagesPlaceholder, HumanMessagePromptTemplate, ChatPromptTemplate
from langchain.agents import OpenAIFunctionsAgent # Depriciated
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import trim_messages

from tools.sql import run_query_tool, list_tables, describe_table_tool
from tools.report import write_report_tool
from handlers.chat_model_start_handler import ChatModelStartHandler

load_dotenv()

handler = ChatModelStartHandler()

# 1. LLM
chat = ChatOpenAI(
    callbacks=[handler]
)

# 2. Database schema
tables = list_tables()


# 3. Prompt
prompt = ChatPromptTemplate(
    messages=[
        SystemMessage(content=(
            "You are an AI that has access to SQLite database. \n"
            f"The database has tables: {tables}\n"
            "Do not assume table/column names. Always use the describe_table function first."
        )),
        MessagesPlaceholder(variable_name="history"),         # store conversation
        HumanMessagePromptTemplate.from_template("{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad") # required by agent
    ]
)

# 4. Tools
tools = [run_query_tool, describe_table_tool, write_report_tool]

# 5. Agent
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

# 7. Wrap with RunnableWithMessageHistory
agent_with_memory = RunnableWithMessageHistory(
    agent_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# 8. Add message trimming (keep recent, trim old)
trimmer = trim_messages(
    max_tokens=500,   # keep conversations short
    strategy="last",  # keep last messages
    token_counter=chat,
    start_on="human"
)

# === USAGE ===
config = {"configurable": {"session_id": "user123"}}

# # First question
# response1 = agent_with_memory.invoke(
#     {"input": "How many orders are there? Write the result to a report file."},
#     config=config
# )

# # Follow-up question, uses memory
# response2 = agent_with_memory.invoke(
#     {"input": "What is the count?"},
#     config=config
# )

# print("Response 1:", response1)
# print("Response 2:", response2)


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    while True:
        user_query = input("\nYou: ")
        if user_query.lower() in ["exit", "quit"]:
            break
        result = agent_with_memory.invoke(
            {"input": user_query},
            config=config
        )
        print(result['output'])
