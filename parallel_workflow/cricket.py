from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI()

class CricketState(TypedDict):
    runs: int
    balls: int
    fours: int
    sixes: int
    strike_rate: float
    ballsperboundary: float
    boundary_percentage: float
    summary: str


graph = StateGraph(CricketState)

def calculate_strike_rate(state: CricketState) -> CricketState:
    strike_rate = (state['runs'] / state['balls']) * 100
    return {'strike_rate': strike_rate}

def calculate_ballsperboundary(state: CricketState) -> CricketState:
    total_boundaries = state['fours'] + state['sixes']
    ballsperboundary = state['balls'] / total_boundaries
    return {'ballsperboundary': ballsperboundary}

def calculate_boundary_percentage(state: CricketState) -> CricketState:
    total_boundaries = state['fours']*4 + state['sixes']*6
    boundary_percentage = (total_boundaries / state['runs']) * 100
    return {'boundary_percentage': boundary_percentage}

def summary(state: CricketState) -> CricketState:
    summary=f"""
    Strike Rate: {state['strike_rate']}
    Balls per Boundary: {state['ballsperboundary']}
    Boundary Percentage: {state['boundary_percentage']}
    """
    return {'summary': summary}


# add nodes
graph.add_node('calculate_strike_rate', calculate_strike_rate)
graph.add_node('calculate_ballsperboundary', calculate_ballsperboundary)
graph.add_node('calculate_boundary_percentage', calculate_boundary_percentage)
graph.add_node('summary', summary)


# add edges
graph.add_edge(START, 'calculate_strike_rate')
graph.add_edge(START, 'calculate_ballsperboundary')
graph.add_edge(START, 'calculate_boundary_percentage')
graph.add_edge('calculate_strike_rate', 'summary')
graph.add_edge('calculate_ballsperboundary', 'summary')
graph.add_edge('calculate_boundary_percentage', 'summary')
graph.add_edge('summary', END)


workflow = graph.compile()

# img_bytes = workflow.get_graph().draw_mermaid_png()

# with open("graph.png", "wb") as f:
#     f.write(img_bytes)

# print("Graph saved to graph.png")

initial_state = {'runs' : 100, 'balls' : 50, 'fours' : 10, 'sixes' : 5}

final_state = workflow.invoke(initial_state)
print(final_state['summary'])