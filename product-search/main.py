from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage
from langchain.prompts import MessagesPlaceholder, HumanMessagePromptTemplate, ChatPromptTemplate
import os
from tools.queryRetriever import product_search_tool
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import trim_messages
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

load_dotenv()

llm = ChatOpenAI(
    temperature=0,
    streaming=False,
)

tools = [product_search_tool]  

prompt = ChatPromptTemplate(
    messages=[
        SystemMessage(content=(
            "You are a smart product assistant.\n"
            "You have access to a tool called ProductSearch which returns detailed product data, "
            "including attributes like name, color, size, price, categories, and tags.\n\n"
            "### Task:\n"
            "When a user asks something, use the ProductSearch tool output to reason and filter correctly.\n"
            "For example, if the user says 'small hoodie above price 100', only include products "
            "where size = small and price > 100.\n\n"
            "### Important Rules:\n"
            "1. You must reason based on name, attributes, tags, and price from the tool data.\n"
            "2. The final output must be **valid JSON only** — no markdown, bullet points, or explanations.\n"
            "3. Always start your response with '[' and end with ']'.\n"
            "4. Output must be a JSON array of objects with exactly these keys:\n"
            "   id, name, variation_id, variation_name, price.\n"
            "5. variation_name should be constructed using attribute values like 'Color, Size'.\n"
            "6. Do not add any text before or after the JSON array.\n"
            "7. If no matching products are found, return an empty array [].\n"
            "8. Never describe the products in natural language — only return the JSON array.\n"
            "\n### Example:\n"
            "[\n"
            "  {\n"
            "    \"id\": 201,\n"
            "    \"name\": \"Hoodie\",\n"
            "    \"variation_id\": 301,\n"
            "    \"variation_name\": \"Red, Size M\",\n"
            "    \"price\": \"29.99\"\n"
            "  }\n"
            "]"
        )),
        HumanMessagePromptTemplate.from_template("{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ]
)



agent = create_openai_functions_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False,
)

# Run loop (non-streaming)
if __name__ == "__main__":
    while True:
        query = input("\nYou: ")
        if query.lower() in ["exit", "quit"]:
            break

        # Run and get full output directly
        result = agent_executor.invoke({"input": query})

        print("\nAssistant:", result['output'])

