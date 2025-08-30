from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import MessagesPlaceholder, HumanMessagePromptTemplate, ChatPromptTemplate
from langchain_community.chat_message_histories import ChatMessageHistory, FileChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from summaryFileChat import SummarizingFileChatMessageHistory


load_dotenv()


chat = ChatOpenAI()

prompt = ChatPromptTemplate(
    input_variables = ["content", "messages"],
    messages= [
        MessagesPlaceholder(variable_name="messages"),
        HumanMessagePromptTemplate.from_template("{content}")
    ]
)

chain = prompt | chat 

# Storage for conversation history per session
store = {}


def get_history(session_id: str):
    if session_id not in store:
        #Using chat memory
        #store[session_id] = ChatMessageHistory()

        #Using Jsonfile
        #store[session_id] = FileChatMessageHistory(file_path=f"{session_id}.json")
    
        #using Custom Function to store summarized text in Jsonfile
        store[session_id] = SummarizingFileChatMessageHistory(
            file_path=f"{session_id}.json",
            llm=chat,
            max_messages=3,  # Summarize when exceeding this
            keep_last=2       # Keep last 4 messages intact
        )
    
    return store[session_id]


# Wrap chain with message history
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="content",   # what user types
    history_messages_key="messages" # matches MessagesPlaceholder
)


session_id = "user1"
while True:
    content = input(">>")
    if not content.strip():
        break  # Exit on empty input
    try:
        result = chain_with_history.invoke(
            {"content": content},
            config={"configurable": {"session_id": session_id}}
        )
        print(result.content)
    except Exception as e:
        print("Error:", e)

