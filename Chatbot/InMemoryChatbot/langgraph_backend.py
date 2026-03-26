from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Literal, Annotated
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from pydantic import BaseModel, Field
import operator
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

class chatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

checkpointer = MemorySaver()

graph = StateGraph(chatState)

def chat_node(state: chatState) -> chatState:
    messages = state['messages']
    response = model.invoke(messages)
    return {'messages': [response]}

graph.add_node('chat_node', chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkpointer)

# for message_chunk, metadata in chatbot.stream(
#     {'messages': [HumanMessage(content = 'What is recipe for pasta')]},
#     config = {'configurable': {'thread_id':'thread-1'}},
#     stream_mode = 'messages'):
#     if message_chunk.content:
#         print(message_chunk.content, end=' ', flush=True)
