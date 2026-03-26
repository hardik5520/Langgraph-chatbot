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

# initial_state = {
#     'messages': [HumanMessage(content="What is the capital of India?")]
# }

# response = chatbot.invoke(initial_state)

# print(response['messages'][-1].content)

thread_id = '1'
while True:
    user_input = input('Type here...')
    print(f"You: {user_input}")
    if user_input.strip() in ['exit', 'quit', 'bye']:
        print("Exiting chatbot. Goodbye!")
        break
    config = {'configurable': {'thread_id': thread_id}}
    response = chatbot.invoke({'messages': [HumanMessage(content=user_input)]}, config=config)
    print(f"Chatbot: {response['messages'][-1].content}")
