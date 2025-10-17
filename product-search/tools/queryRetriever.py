from langchain.tools import StructuredTool
from pydantic.v1 import BaseModel
from retriever import get_matched_products  # updated to LangChain version



# Function to query documents using the retriever
def product_search_tool(query: str):
    print("Search tool is called")
    response = get_matched_products(query)

    formatted_results = []
    for node in response.source_nodes:
        metadata = node.node.metadata or {}
        formatted_results.append({
            "id": metadata.get("id"),
            "name": metadata.get("name"),
            "variation_id": metadata.get("variation_id"),
            "attributes": metadata.get("attributes"),
            "price": metadata.get("price"),
            "categories": metadata.get("categories"),
            "tags": metadata.get("tags"),
        })

    print("Search tool sent back results")
    return formatted_results
    # result = {
    #     "products": formatted_results if formatted_results else [],
    #     "message": "Products found" if formatted_results else "No relevant products found"
    # }

    
    # return result



# Argument schema for structured tool
class ArgSchema(BaseModel):
    query: str


# Create the LangChain tool
product_search_tool = StructuredTool.from_function(
    name="ProductSearch",
    description=(
        "Use this tool to search for product information, details, or recommendations. "
        "Always call this tool first if the user asks about any product-related query. "
        "If no relevant results are found, return the answer indicating so."
    ),
    func=product_search_tool,
    args_schema=ArgSchema,
)