import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_backend import chatbot
import uuid

# Utility functions
def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id

def reset_chats():
    thread_id = generate_thread_id()
    st.session_state['thread_id']=thread_id
    add_thread(thread_id)
    st.session_state['message_history']=[]

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)
    
def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values
    return state.get('messages', [])


# Session management
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads']=[]

add_thread(st.session_state['thread_id'])

# Sidebar for chat window
st.sidebar.title('Langgraph chatbot') 

if st.sidebar.button('New chat'):
    reset_chats()

st.sidebar.header('My conversations')

for thread_id in st.session_state['chat_threads']:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id']=thread_id 
        messages = load_conversation(thread_id)
        temp_messages = []
        for message in messages:
            if isinstance(message, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            temp_messages.append({'role':role, 'content':message.content})
        st.session_state['message_history'] = temp_messages


# Main UI
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here...')

CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

if user_input:
    st.session_state['message_history'].append({'role':'user', 'content':user_input})
    with st.chat_message('user'):
        st.text(user_input)
    
    # This will not stream the ai messages
    # response = chatbot.invoke({'messages': [HumanMessage(content=user_input)]}, config= config)

    # ai_message = response['messages'][-1].content
    # st.session_state['message_history'].append({'role':'assistant', 'content':ai_message})
    # with st.chat_message('assistant'):
    #     st.text(ai_message)

    #Streaming messages, ie display token as and when they're generated
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content = user_input)]},
                config = CONFIG,
                stream_mode = 'messages'
            )
        )
    st.session_state['message_history'].append({'role':'assistant', 'content':ai_message})