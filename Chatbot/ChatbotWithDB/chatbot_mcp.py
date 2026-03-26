from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import requests

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

client = MultiServerMCPClient({
    "arith":{
        "transport":"stdio",
        "command":"python3",
        "args":["/Users/hardik/Documents/langgraph/MCP Server/calculator_server.py"]
    }
})

# -------------------
# Tools
# -------------------

search_tool = DuckDuckGoSearchRun(region="us-en")

# -------------------
# State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# -------------------
# Nodes
# -------------------
async def build_graph():    

    tools = await client.get_tools() + [search_tool]
    # print(tools)
    llm_with_tools = model.bind_tools(tools)

    async def chat_node(state: ChatState):
        """LLM node that may answer or request a tool call."""
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges("chat_node",tools_condition)
    graph.add_edge('tools', 'chat_node')

    chatbot = graph.compile()

    return chatbot

async def main():
    chatbot=await build_graph()

    result=await chatbot.ainvoke({"messages":[HumanMessage(content="Find the sum of 7 and 23")]})
    print(result['messages'][-1].content)

if __name__ == "__main__":
    asyncio.run(main())


