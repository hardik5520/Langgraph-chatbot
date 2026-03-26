from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

class chatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

connection = sqlite3.connect(database="chatbot.db", check_same_thread=False)

checkpointer = SqliteSaver(connection)

graph = StateGraph(chatState)


def chat_node(state: chatState) -> chatState:
    messages = state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}


graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

def retreive_all_threads():
    all_threads=set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)

