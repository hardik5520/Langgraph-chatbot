from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI()

class LLMState(TypedDict):
    question: str
    answer: str

graph = StateGraph(LLMState)

def LLM_QA(state: LLMState) -> LLMState:
    """Node to perform LLM question-answering."""
    question = state['question']
    prompt = f"Answer the following question: {question}"
    answer = model.invoke(prompt).content
    state['answer'] = answer
    return state

# add nodes
graph.add_node('LLM_QA', LLM_QA)

# add edges
graph.add_edge(START, 'LLM_QA')
graph.add_edge('LLM_QA', END)

graph_compiled = graph.compile()

# img_bytes = graph_compiled.get_graph().draw_mermaid_png()

# with open("graph.png", "wb") as f:
#     f.write(img_bytes)

# print("Graph saved to graph.png")

initial_state = {'question' : "How far is moon from earth?"}

final_state = graph_compiled.invoke(initial_state)
print(final_state)



