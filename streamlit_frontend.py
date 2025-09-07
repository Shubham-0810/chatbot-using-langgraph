import streamlit as st
from langgraph_backend import chatbot, retrieve_all_threads, generate_chat_name, persist_chat_name_metadata, delete_thread_from_checkpointer
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
from concurrent.futures import ThreadPoolExecutor


EXECUTOR = ThreadPoolExecutor(max_workers= 1)

# ************************************************* Utility functions ***************************************************

def gen_chat_name_background(user_input, thread_id):
    config = {"configurable": {"thread_id": thread_id, 'checkpoint_ns': ''}}
    state = chatbot.get_state(config=config)

    if "chat_name" in (state.metadata or {}):
        return  state.metadata['chat_name']

    chat_name = generate_chat_name(user_input)
    return chat_name


def generate_thread_id():
    thread_id = f"""{st.session_state['user_id']}_{uuid.uuid4()}"""
    return thread_id

def generate_user_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []
    st.session_state['has_new_chat'] = True
    st.session_state['current_view_thread'] = st.session_state['thread_id']

def goto_new_chat():
    st.session_state['thread_id'] = st.session_state['chat_threads'][0]
    st.session_state['message_history'] = []
    st.session_state['current_view_thread'] = st.session_state['thread_id']

def change_user(user_id):
    st.session_state['user_id'] = str(user_id)
    st.session_state['chat_threads'] = retrieve_all_threads(st.session_state['user_id'])
    reset_chat()


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].insert(0, thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config= {'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])

def get_chat_name(thread_id):

    latest_state = chatbot.get_state(config= {'configurable': {'thread_id': thread_id}})
    metadata = getattr(latest_state, "metadata", {}) or {}
    chat_name= metadata.get("chat_name", "New chat")
    chat_name = chat_name.strip() if isinstance(chat_name, str) else chat_name
    return chat_name


def delete_thread(thread_id):

    # Remove from current session state
    st.session_state['chat_threads'].remove(thread_id)

    # Goto new chat or remain in current chat
    if st.session_state['thread_id'] == thread_id:
        if st.session_state['has_new_chat'] == True:
            goto_new_chat()
        else:
            reset_chat()
    
    st.rerun()




# ************************************************* Session Setup ********************************************************
if 'user_id' not in st.session_state:
    st.session_state['user_id'] = generate_user_id()


if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []


if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()


if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads(st.session_state['user_id'])

if 'has_new_chat' not in  st.session_state:
    st.session_state['has_new_chat'] = True

if 'current_view_thread' not in st.session_state:
    st.session_state['current_view_thread'] = st.session_state['thread_id']

add_thread(st.session_state['thread_id'])

# ************************************************* Sidebar UI *********************************************************

st.sidebar.title('LangGraph Chatbot')


if st.sidebar.button('Start a New Chat'):
    if st.session_state['has_new_chat'] == False:
        reset_chat()
    else:
        if (st.session_state['thread_id'] == st.session_state['chat_threads'][0]):
            pass    
        else:
            goto_new_chat()


st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads']:

    container= st.sidebar.container()
    col1, col2 = container.columns([4,1])

    chat_name = get_chat_name(thread_id)
    display_chat_header = chat_name

    with col1:
        if st.session_state['current_view_thread'] == thread_id:
            # Use HTML-styled button for active chat
            st.markdown(
                f"""
                <button style="
                    border: 2px solid #4CAF50;
                    border-radius: 8px;
                    padding: 6px 12px;
                    width: 100%;
                    text-align: center;
                    background-color: transparent;
                    font-weight: bold;
                ">{display_chat_header}</button>
                """,
                unsafe_allow_html=True
            )
        else:
            # Normal Streamlit button
            if st.button(display_chat_header, key=thread_id, use_container_width=True):
                st.session_state['current_view_thread'] = thread_id
                st.session_state['thread_id'] = thread_id
                messages = load_conversation(thread_id)

                temp_messages = []
                for message in messages:
                    if isinstance(message, HumanMessage):
                        
                        temp_messages.append({'role': 'user', 'content': message.content})
                    elif isinstance(message, AIMessage):
                        # only keep messages from final response node
                        if (
                            isinstance(message.content, str)
                            and len(message.content.strip())
                            # and message.additional_kwargs.get("langgraph_node") == "final_response_node"
                        ):
                            temp_messages.append({'role': 'assistant', 'content': message.content})
                
                st.session_state['message_history'] = temp_messages
                st.rerun()
        
    
    with col2:
        if st.session_state['has_new_chat'] == False:
            if st.button('🗑️', key=f'{thread_id}_del'):
                delete_thread(thread_id)
                
        else:
            if thread_id != st.session_state['chat_threads'][0]:
                if st.button('🗑️', key=f'{thread_id}_del'):
                    delete_thread(thread_id)
                    
        


# ************************************************* Main UI ************************************************************

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

user_input = st.chat_input(placeholder="""What's on your mind today?""")

if user_input:


    if st.session_state['has_new_chat'] == True and len(st.session_state['message_history']) == 0:
        st.session_state['has_new_chat'] = False
    
    chat_state = chatbot.get_state(config= {'configurable': {'thread_id': st.session_state['thread_id']}})
    metadata = chat_state.metadata or {}

    if 'chat_name' not in metadata:
        future = EXECUTOR.submit(gen_chat_name_background, user_input, st.session_state['thread_id'])


    st.session_state['message_history'].append({'role': 'user', 'content': user_input})

    with st.chat_message('user'):
        st.text(user_input)

    
    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}, 'metadata': metadata}    
    

    with st.chat_message('assistant'):

        # ✅ Added tool-handling logic from temporary frontend
        status_holder = {"box": None}
        message_placeholder = st.empty()
        

        def ai_only_stream():
            full_response = ""

            for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            ):
                # Show tool usage
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream assistant tokens
                if isinstance(message_chunk, AIMessage) and isinstance(message_chunk.content, str) and metadata.get('langgraph_node') == 'final_response_node':
                    full_response += message_chunk.content
                    message_placeholder.markdown(full_response + "|")  

            # Finalize assistant output
            message_placeholder.markdown(full_response)
            return full_response

        

    ai_message = ai_only_stream()

    if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    if 'chat_name' not in metadata:
        persist_chat_name_metadata(chatbot, {'configurable': {'thread_id': st.session_state['thread_id'], 'checkpoint_ns': ''}}, future.result())        
        st.rerun()

    if len(st.session_state['message_history']) > 0:
        st.session_state['chat_threads'].remove(st.session_state['thread_id'])
        if st.session_state['has_new_chat'] == True:
            st.session_state['chat_threads'][0]  = st.session_state['thread_id']
            st.session_state['has_new_chat'] = False
        else:
            st.session_state['chat_threads'].insert(0, st.session_state['thread_id'])
        st.rerun()
