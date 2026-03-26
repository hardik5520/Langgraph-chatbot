from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Literal
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

class sentiment_schema(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="Sentiment of the review")

class diagnosis_schema(BaseModel):
    issue_type: Literal['billing', 'technical', 'service', 'Performance', 'other'] = Field(description="Type of issue mentioned in the review")
    tone: Literal['disappointed', 'angry', 'neutral'] = Field(description="Tone of the review")
    urgency_level: Literal['low', 'medium', 'high'] = Field(description="Urgency level of the review")


structured_model = model.with_structured_output(sentiment_schema)
structured_model2 = model.with_structured_output(diagnosis_schema)

review = "The app is really slow and laggy."

class ReviewState(TypedDict):
    review: str
    sentiment: Literal['positive', 'negative']
    diagnosis: dict
    response: str

graph = StateGraph(ReviewState)

def find_sentiment(state: ReviewState) -> ReviewState:
    prompt = f"Please read the following review and classify its sentiment as positive or negative. \n Review: {state['review']}"
    response = structured_model.invoke(prompt)
    return {'sentiment': response.sentiment}

def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    if state['sentiment'] == 'positive':
        return "positive_response"
    else:
        return "run_diagnosis"

def positive_response(state: ReviewState) -> ReviewState:
    response = "Thank you for your positive review! We're glad you had a great experience." #or geenrat using LLM
    return {'response': response}

def negative_response(state: ReviewState) -> ReviewState:
    response = "Thank you for your negative review. We're sorry to hear about your experience." #or generate using LLM
    return {'response': response}

def run_diagnosis(state: ReviewState) -> ReviewState:
    prompt = f"Please read the following negative review \n\n Review: {state['review']} \n\n and return issue_type, tone and urgency_level of the review."
    response = structured_model2.invoke(prompt)
    return {'diagnosis': response.model_dump()}


graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_response", negative_response)



graph.add_edge(START, "find_sentiment")
graph.add_conditional_edges("find_sentiment", check_sentiment)
graph.add_edge("run_diagnosis", "negative_response")
graph.add_edge("positive_response", END)
graph.add_edge("negative_response", END)

workflow = graph.compile()

initial_state = {'review': review}

result = workflow.invoke(initial_state)

print(result)




