
def extract_text(response) -> str:
    """
    Extract plain text from OpenAI, LangChain,
    or LangGraph response objects.
    """

    if response is None:
        return ""

    # OpenAI Responses API
    output_text = getattr(response, "output_text", None)

    if isinstance(output_text, str) and output_text:
        return output_text.strip()

    # LangChain AIMessage
    if hasattr(response, "content"):
        return extract_text(response.content)

    # OpenAI response dictionary
    if isinstance(response, dict):

        if isinstance(response.get("text"), str):
            return response["text"].strip()

        if "content" in response:
            return extract_text(response["content"])

        if "output" in response:
            return extract_text(response["output"])

        return ""

    # List of text blocks
    if isinstance(response, list):

        parts = []

        for item in response:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))

                elif "content" in item:
                    parts.append(extract_text(item["content"]))

            elif hasattr(item, "text"):
                parts.append(item.text)

        return "\n".join(
            part.strip()
            for part in parts
            if isinstance(part, str) and part.strip()
        )

    # Plain string
    if isinstance(response, str):
        return response.strip()

    return str(response)
