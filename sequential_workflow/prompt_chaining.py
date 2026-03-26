from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI()

class BlogState(TypedDict):
    title: str
    outline: str
    content: str

graph = StateGraph(BlogState)

def create_outline(state: BlogState) -> BlogState:
    # fetch title
    title = state['title']
    # call llm to create outline
    prompt = f"Generate a detailed outline for a blog post with the topic: {title}"
    outline = model.invoke(prompt).content
    # update state with outline
    state['outline'] = outline
    return state

def create_blog(state: BlogState) -> BlogState:
    # fetch title
    title = state['title']
    # fetch outline
    outline = state['outline']
    # call llm to create blog content
    prompt = f"Write a detailed blog post based on the title- {title} using the following outline: \n {outline}"
    content = model.invoke(prompt).content
    # update state with blog content
    state['content'] = content
    return state

# add nodes
graph.add_node('create_outline', create_outline)
graph.add_node('create_blog', create_blog)


# add edges
graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'create_blog')
graph.add_edge('create_blog', END)

workflow = graph.compile()

initial_state = {'title' : "Rise of AI in software development"}

final_state = workflow.invoke(initial_state)
print(final_state['outline'])