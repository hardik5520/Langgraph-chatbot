from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Literal, Annotated
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
import operator

# Load environment variables from .env file
load_dotenv()

generator_llm = ChatOpenAI(model="gpt-4o-mini")
evaluator_llm = ChatOpenAI(model="gpt-4o")
optimizer_llm = ChatOpenAI(model="gpt-4o-mini")

class TweetEvaluationSchema(BaseModel):
    evaluation: Literal['approved', 'needs improvement'] = Field(..., description="Overall evaluation of the tweet")
    feedback: str = Field(..., description="Detailed feedback on the tweet")

structured_evaluator_llm = evaluator_llm.with_structured_output(TweetEvaluationSchema)

class TweetState(TypedDict):
    topic: str
    tweet: str
    evaluation: Literal['approved', 'needs improvement']
    feedback: str
    iteration: int
    max_iterations: int
    tweet_history: Annotated[list[str], operator.add]
    feedback_history: Annotated[list[str], operator.add]

graph = StateGraph(TweetState)

def generator_tweet(state: TweetState) -> TweetState:
    
    messages = [
        SystemMessage(content="You are a funny and clever Twitter/X influencer."),
        HumanMessage(content=f"""
            Write a short, original, and hilarious tweet on the topic: "{state['topic']}".

            Rules:
            - Do NOT use question-answer format.
            - Max 280 characters.
            - Use observational humor, irony, sarcasm, or cultural references.
            - Think in meme logic, punchlines, or relatable takes.
            - Use simple, day to day english
            - This is version {state['iteration'] + 1}.
            """)
        ]
    response = generator_llm.invoke(messages).content
    return {'tweet': response, 'tweet_history': [response]}

def evaluate_tweet(state: TweetState) -> TweetState:
    messages = [
        SystemMessage(content="You are a strict Twitter/X content moderator."),
        HumanMessage(content=f"""
            Evaluate the following tweet based on humor, originality, and relevance to the topic "{state['topic']}":

            Tweet: "{state['tweet']}"

            Provide feedback on what works and what doesn't, and conclude with an overall evaluation of either 'approved' or 'needs improvement'.
            """)
        ]
    response = structured_evaluator_llm.invoke(messages)
    return {'evaluation': response.evaluation, 'feedback': response.feedback, 'feedback_history': [response.feedback]}

def optimize_tweet(state: TweetState) -> TweetState:
    messages = [
        SystemMessage(content="You are a witty Twitter/X influencer who is trying to optimize their tweet based on feedback."),
        HumanMessage(content=f"""
            Here is the original tweet: "{state['tweet']}"

            Feedback: "{state['feedback']}"

            Please rewrite the tweet to improve it based on the feedback. Keep it short, original, and hilarious while adhering to the rules of Twitter/X content.
            """)
        ]
    response = optimizer_llm.invoke(messages).content
    iteration = state['iteration'] + 1
    return {'tweet': response, 'iteration': iteration, 'tweet_history': [response]}

def route_evaluation(state: TweetState) -> TweetState:
    if state['evaluation'] == 'approved' or state['iteration'] >= state['max_iterations']:
        return 'approved'
    else:
        return 'needs improvement'

graph.add_node('generate_tweet', generator_tweet)
graph.add_node('evaluate_tweet', evaluate_tweet)
graph.add_node('optimize_tweet', optimize_tweet)

graph.add_edge(START, 'generate_tweet')
graph.add_edge('generate_tweet', 'evaluate_tweet')
graph.add_conditional_edges('evaluate_tweet', route_evaluation, {
    'approved': END,
    'needs improvement': 'optimize_tweet'
})
graph.add_edge('optimize_tweet', 'evaluate_tweet')

workflow = graph.compile()

initial_state = {
    'topic': "the struggles of working from home",
    'iteration': 1,
    'max_iterations': 3
}

final_state = workflow.invoke(initial_state)

print(final_state)
