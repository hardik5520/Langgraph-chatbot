from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
import operator

# Sample data
essay = """
# Artificial Intelligence: Transforming the Modern World

Artificial Intelligence (AI) has emerged as one of the most transformative technologies of the 21st century. At its core, AI refers to computer systems designed to perform tasks that typically require human intelligence—such as learning from experience, recognizing patterns, understanding language, and making decisions.

## The Evolution of AI

From early rule-based systems to today's deep learning models, AI has evolved dramatically. Machine learning enables systems to improve through data and experience rather than explicit programming. Neural networks, inspired by the human brain, have powered breakthroughs in image recognition, natural language processing, and autonomous systems. Large language models like GPT have demonstrated remarkable abilities in understanding and generating human language.

## Real-World Applications

AI's impact spans across industries. In healthcare, it aids diagnosis and drug discovery. In finance, it detects fraud and optimizes trading. Autonomous vehicles promise safer transportation, while AI assistants enhance productivity across sectors. Recommendations algorithms shape how we discover content online, and computer vision systems enhance security and manufacturing.

## Opportunities and Challenges

AI presents immense potential for solving complex problems—from climate modeling to scientific research. However, it raises important questions about job displacement, algorithmic bias, data privacy, and ethical decision-making. As AI systems become more powerful and autonomous, responsible development and governance frameworks are essential.

## The Future

The field continues to evolve rapidly. The challenge ahead lies in harnessing AI's benefits while addressing its risks through thoughtful oversight, transparency, and inclusive dialogue between technologists, policymakers, and society. AI will likely remain a defining force shaping humanity's future for decades to come.
"""

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

# define schema for structured output
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback of the essay")
    score: int = Field(description="Score of the essay on a scale of 1 to 10", ge=0, le=10)

# create a structured model with the defined schema
structured_model = model.with_structured_output(EvaluationSchema)

# create a prompt for the model
prompt = f"Please read the following essay and provide a  feedback along with a score from 1 to 10. \n Essay: {essay}"

# define state
class EssayState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str #depth of analysis
    clarity_feedback: str #clarity of thoughts
    overall_feedback: str #overall feedback
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float

# create a state graph
graph = StateGraph(EssayState)

# helper functions, ie function on diff nodes to evaluate different aspects of the essay
def evaluate_language(state: EssayState) -> EssayState:
    prompt = f"Evaluate the language used in the following essay and provide feedback along with a score from 1 to 10. \n Essay: {state['essay']}"
    response = structured_model.invoke(prompt)
    return {'language_feedback': response.feedback, 'individual_scores': [response.score]}

def evaluate_analysis(state: EssayState) -> EssayState:
    prompt = f"Evaluate the depth of analysis in the following essay and provide feedback along with a score from 1 to 10. \n Essay: {state['essay']}"
    response = structured_model.invoke(prompt)
    return {'analysis_feedback': response.feedback, 'individual_scores': [response.score]}

def evaluate_clarity(state: EssayState) -> EssayState:
    prompt = f"Evaluate the clarity of thoughts in the following essay and provide feedback along with a score from 1 to 10. \n Essay: {state['essay']}"
    response = structured_model.invoke(prompt)
    return {'clarity_feedback': response.feedback, 'individual_scores': [response.score]}

def compile_feedback(state: EssayState) -> EssayState:
    prompt = f"Based on the following feedback, compile an overall feedback for the essay. \n Language Feedback: {state['language_feedback']} \n Analysis Feedback: {state['analysis_feedback']} \n Clarity Feedback: {state['clarity_feedback']} "
    response = model.invoke(prompt).content
    avg_score = sum(state['individual_scores']) / len(state['individual_scores'])
    return {'overall_feedback': response, 'avg_score': avg_score}


# add nodes
graph.add_node('evaluate_language', evaluate_language)
graph.add_node('evaluate_analysis', evaluate_analysis)
graph.add_node('evaluate_clarity', evaluate_clarity)
graph.add_node('compile_feedback', compile_feedback)

# add edges
graph.add_edge(START, 'evaluate_language')
graph.add_edge(START, 'evaluate_analysis')  
graph.add_edge(START, 'evaluate_clarity')
graph.add_edge('evaluate_language', 'compile_feedback')
graph.add_edge('evaluate_analysis', 'compile_feedback')
graph.add_edge('evaluate_clarity', 'compile_feedback')
graph.add_edge('compile_feedback', END)

# compile the graph into a workflow
workflow = graph.compile()

initial_state = {'essay': essay}

final_state = workflow.invoke(initial_state)

print(final_state)