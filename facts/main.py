from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings()

loader = TextLoader("facts.txt")

# Split facts line-by-line
text_splitter = CharacterTextSplitter(
    separator="\n",    # break at newlines
    chunk_size=300,    # bigger than most facts so each stays whole
    chunk_overlap=0
)

docs = loader.load_and_split(text_splitter=text_splitter)

db = Chroma.from_documents(
    docs,
    embedding=embeddings,
    persist_directory="emb"
)

query = "what is an interesting fact about english language?"
# results = db.similarity_search_with_score(query, k=4)
results = db.similarity_search(query, k=1)

for result in results:
    print("\n")
    print(result.page_content)
# for doc in docs:
#     print(doc.page_content)
#     print("\n")