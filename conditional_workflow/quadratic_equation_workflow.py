from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Literal

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI()

class QuadraticState(TypedDict):
    a: float
    b: float
    c: float
    eqn: str
    discriminant: float
    result: str

graph = StateGraph(QuadraticState)

def show_equation(state: QuadraticState) -> QuadraticState:
    eqn = f"{state['a']}x^2 + {state['b']}x + {state['c']}"
    return {'eqn': eqn}

def calculate_disc(state: QuadraticState) -> QuadraticState:
    disc = state['b']**2 - 4*state['a']*state['c']
    return {'discriminant': disc}

def real_roots(state: QuadraticState) -> QuadraticState:
    root1 = (-state['b'] + state['discriminant']**0.5) / (2*state['a'])
    root2 = (-state['b'] - state['discriminant']**0.5) / (2*state['a'])
    result = f"Two distinct real roots: {root1} and {root2}"
    return {'result': result}

def repeated_roots(state: QuadraticState) -> QuadraticState:
    root = -state['b'] / (2*state['a'])
    result = f"One repeated real root: {root}"
    return {'result': result}

def no_real_roots(state: QuadraticState) -> QuadraticState:
    result = "No real roots"
    return {'result': result}

def check_condition(state: QuadraticState) -> Literal['real_roots', 'repeated_roots', 'no_real_roots']:
    if state['discriminant'] > 0:
        return 'real_roots'
    elif state['discriminant'] == 0:
        return 'repeated_roots'
    else:
        return 'no_real_roots'

graph.add_node('show_equation', show_equation)
graph.add_node('calculate_disc', calculate_disc)
graph.add_node('real_roots', real_roots)
graph.add_node('repeated_roots', repeated_roots)
graph.add_node('no_real_roots', no_real_roots)

graph.add_edge(START, 'show_equation')
graph.add_edge('show_equation', 'calculate_disc')
graph.add_conditional_edges('calculate_disc', check_condition)
graph.add_edge('real_roots', END)
graph.add_edge('repeated_roots', END)
graph.add_edge('no_real_roots', END)

workflow = graph.compile()

initial_state = {'a': 1, 'b': -3, 'c': 2}

result = workflow.invoke(initial_state)

print(result)

