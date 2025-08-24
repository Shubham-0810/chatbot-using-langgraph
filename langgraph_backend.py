from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import streamlit as st
import os

load_dotenv()

openai_api_key = st.secrets.get('OPENAI_API_KEY') or os.getenv('OPENAI_API_KEY')
google_api_key = st.secrets.get('GOOGLE_API_KEY') or os.getenv('GOOGLE_API_KEY')

model1 = ChatOpenAI(
    model= 'z-ai/glm-4.5-air:free',
    base_url= 'https://openrouter.ai/api/v1',
    api_key= openai_api_key
)

model2 = ChatGoogleGenerativeAI(
    model = 'gemini-2.5-flash-lite',
    api_key= google_api_key
)

llm = model2

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages= state['messages']
    response= llm.invoke(messages)
    return {'messages': [response]}



checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)


chatbot = graph.compile(checkpointer= checkpointer)

def retrieve_all_threads(user_id):
    seen = set()
    all_threads = []
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config['configurable']['thread_id']
        if  (str(thread_id).startswith(str(user_id))) and thread_id not in seen:
            all_threads.append(thread_id)
            seen.add(thread_id)

    return all_threads


def delete_thread_from_checkpointer(thread_id):

    checkpointer._store = [
        cp for cp in checkpointer._store
        if cp.config["configurable"]["thread_id"] != thread_id
    ]
        


def generate_chat_name(user_input):

    prompt= f"""
Your task is to generate a small and concise title which should be less than 5 words using the user's chat input which is as the following - {user_input}
DO NOT RETURN ANYTHING ELSE JUST RETURN THE HEADER
"""
    
    response = llm.invoke(prompt)
    return response.content


def persist_chat_name_metadata(chatbot, config, chat_name):
    # Copy current values + metadata
    curr_checkpoint = chatbot.checkpointer.get(config=config)
    new_metadata = dict(chatbot.get_state(config=config).metadata or {})
    new_metadata["chat_name"] = chat_name

    # Write through the checkpointer
    chatbot.checkpointer.put(
        config=config,
        checkpoint= curr_checkpoint,
        metadata= new_metadata,
        new_versions= {}
    )

    


