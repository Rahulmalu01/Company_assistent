
def extract_text(content) -> str:
    """
    Convert LangChain/OpenAI response content
    into a clean plain-text string.
    """

    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

                elif isinstance(item.get("text"), str):
                    text_parts.append(item["text"])

            elif hasattr(item, "text"):
                text_parts.append(item.text)

        return "\n".join(
            part.strip()
            for part in text_parts
            if isinstance(part, str) and part.strip()
        )

    return str(content).strip()
