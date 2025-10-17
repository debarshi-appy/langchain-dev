from llama_index.core import Document


def transform_woocommerce_to_documents(product_data):
    USER_ID         = "user_1001"

    """
    Transform WooCommerce product JSON into LlamaIndex Document objects.
    Handles both simple and variable products.

    Args:
        product_data (dict): WooCommerce product JSON

    Returns:
        list[Document]: List of LlamaIndex Documents
    """

    documents = []

    product_id = product_data.get("id")
    product_name = product_data.get("name")
    product_type = product_data.get("type")
    product_description = product_data.get("description") or ""
    product_short_description = product_data.get("short_description") or ""
    categories = [cat["name"] for cat in product_data.get("categories", [])]
    tags = [tag["name"] for tag in product_data.get("tags", [])]

    base_metadata = {
        "id": product_id,
        "name": product_name,
        "type": product_type,
        "categories": categories,
        "tags": tags,
        "permalink": product_data.get("permalink"),
    }

    if product_type == "variable":
        for variation in product_data.get("variations", []):
            variation_id = variation.get("id")
            attributes = {attr["name"]: attr["option"] for attr in variation.get("attributes", [])}

            metadata = {
                **base_metadata,
                "variation_id": variation_id,
                "sku": variation.get("sku"),
                "price": variation.get("price"),
                "attributes": attributes,
                "user_id": USER_ID  # for filtering
            }

            text_content = f"""
            Product: {product_name}
            Type: Variable
            Variation ID: {variation_id}
            Attributes: {attributes}
            Price: {variation.get("price")}
            SKU: {variation.get("sku")}
            Categories: {", ".join(categories)}
            Tags: {", ".join(tags)}
            Description: {product_description}
            Short Description: {product_short_description}
            """

            documents.append(Document(text=text_content.strip(), metadata=metadata))

    else:  # simple product
        metadata = {
            **base_metadata,
            "sku": product_data.get("sku"),
            "price": product_data.get("price"),
        }

        text_content = f"""
        Product: {product_name}
        Type: Simple
        Price: {product_data.get("price")}
        SKU: {product_data.get("sku")}
        Categories: {", ".join(categories)}
        Tags: {", ".join(tags)}
        Description: {product_description}
        Short Description: {product_short_description}
        """

        documents.append(Document(text=text_content.strip(), metadata=metadata))

    return documents
