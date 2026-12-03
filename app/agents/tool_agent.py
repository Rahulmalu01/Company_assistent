from langgraph.prebuilt import ToolNode
from app.services.azure import get_chat_model
from app.tools import TOOLS

def get_tool_calling_model():
    model = get_chat_model()
    return model.bind_tools(TOOLS)

def get_tool_node():
    return ToolNode(TOOLS)
