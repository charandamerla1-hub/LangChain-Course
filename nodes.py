from dotenv import load_dotenv
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm,tools

load_dotenv()

SYSTEM_MESSAGE = """
You are a helpful assitant that can use tools to answer questions
"""

def run_agent_reasoning(state:MessagesState) -> MessagesState:
    """
    Run the reasoning agent node 
    """
    response  = llm.invoke([{"role":"user","content":SYSTEM_MESSAGE},*state["messages"]])
    return{"messages":[response]}

tool_node = ToolNode(tools)

