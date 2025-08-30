from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableMap, RunnableLambda
import argparse

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="return list of numbers")
parser.add_argument("--language", default="python")
args = parser.parse_args()

llm = OpenAI(
    temperature=0.7
)

code_prompt = PromptTemplate(
    template="Write a very short {language} function that will permform {task}",
    input_variables=["language", "task"]
)

test_prompt = PromptTemplate(
    template="Show the Origianl function and write a test for the following Code:\n {code}",
    input_variables=["language", "code"]
)


## WAY 1
# # Step 1: user input → code
# code_chain = code_prompt | llm

# # Step 2: take code from step1 output → explanation
# # RunnablePassthrough lets us pass along the intermediate 'code' key
# chain = (
#     {
#         "code": code_chain,
#         "language": RunnablePassthrough(),  # keeps original inputs if needed later
#     }
#     | test_prompt
#     | llm
# )


## WAY 2
# Step 1: user input → code
step1 = code_prompt | llm

# Step 2: code → explanation
wrap_code = RunnableLambda(lambda code_str: {"code": code_str})
step2 = step1 | wrap_code | test_prompt | llm

# Combine into one chain that returns both outputs
chain = RunnableMap({
    "code": step1,
    "test": step2
})

# Run
result = chain.invoke({
    "language": "python",
    "task": "return a list of number up to 10"
})

print(result)