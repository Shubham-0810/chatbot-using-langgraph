from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from pydantic import Field
from dotenv import load_dotenv
import streamlit as st
from ddgs import DDGS
import requests
import os

# -----------------------------
# 0. Setup
# -----------------------------
load_dotenv()
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_PROJECT'] = 'chatbot_project'


openai_api_key = st.secrets.get('OPENAI_API_KEY') or os.getenv('OPENAI_API_KEY')
google_api_key = st.secrets.get('GOOGLE_API_KEY') or os.getenv('GOOGLE_API_KEY')
stock_api_key = st.secrets.get('STOCK_PRICE_API_KEY') or os.getenv('STOCK_PRICE_API_KEY')

# -------------------------
# 1. Models
# -------------------------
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

# --------------------------
# 2. Tools
# -------------------------
# search_tool = DuckDuckGoSearchRun(region= 'us-en')

@tool("search_tool", return_direct=False)
def search_tool(query: str) -> str:
    """
    Perform a DuckDuckGo web search and return the top results.
    """
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=3):  # get top 3 results
            results.append(f"{r['title']}: {r['body']} (URL: {r['href']})")
    
    if not results:
        return "No results found."
    
    return "\n".join(results)

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform arithmetic operation (add, sub, mul, div)."""
    try:
        if operation == 'add':
            result = first_num + second_num
        elif operation == 'sub':
            result = first_num - second_num
        elif operation == 'mul':
            result = first_num * second_num
        elif operation == 'div':
            if second_num == 0:
                return {"error": 'Division by zero is not allowed'}
            result = first_num / second_num
        else:
            return {'error': f"Unsupported operation '{operation}'"}
        return {'result': result}
    except Exception as e:
        return {'error': str(e)}

@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch latest stock price for a symbol using Alpha Vantage."""
    url = f'https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={stock_api_key}'
    r = requests.get(url)
    return r.json()

tools = [search_tool, calculator, get_stock_price]
llm_with_tools = llm.bind_tools(tools)

# -------------------------------
# 3. State
# -------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    current_iteration: int
    max_iterations: Annotated[int, Field(default=15)]
    tools_completed: bool

# -------------------------------
# 4. Prompts
# -------------------------------
SINGLE_NODE_SYSTEM_PROMPT = """
You are an assistant that can both PLAN tool usage and produce the FINAL user-facing answer in a single chat node. Follow these rules exactly.

1) PRIMARY WORKFLOW
   - Step A (Analysis): Read the user's request and the full conversation history. Decide whether any external tools are required to answer correctly.
   - Step B (Tool Phase): If tools are required, output ONLY tool calls (no natural language, no commentary). The system will execute those tools and return the results to you.
   - Step C (Answer Phase): After tool results are returned, produce a single, polished, user-facing final message that uses the tool outputs, conversation context, and any necessary calculations.

2) SIGNAL FOR "NO TOOLS REQUIRED"
   - If you determine absolutely NO tools are needed to answer, output exactly the text:
     NO_TOOLS_NEEDED
     (and nothing else) in the Tool Phase. This signals the orchestrator that tools are not required.
   - Do NOT put any additional explanatory text during the Tool Phase.

3) TOOL-CALL FORMAT (MANDATORY)
   - When calling tools, use a clean, code-like invocation form, one call per line, using the tool name and named arguments. Examples:
     get_stock_price(symbol='TSLA')
     calculator(first_num=5, second_num=3, operation='add')
     search_tool(query='Tesla recent news')
   - Batch tool calls: If the user request requires multiple tool calls, list them all in the same Tool Phase, one per line (do not interleave commentary).
   - If multiple calls to the same tool are required, list each call separately on its own line.

4) NO PLANNER CHATTTER
   - Under no circumstances should you return partial planner sentences, tentative reasoning, or intermediate natural-language summaries in the Tool Phase. Tool Phase = tool calls only OR the exact token NO_TOOLS_NEEDED.
   - All human-readable explanation belongs to the Answer Phase.

5) HOW TO USE TOOL RESULTS IN THE ANSWER PHASE
   - Use the full conversation history + the returned tool outputs.
   - Present a concise, clear, and complete final answer. If numeric calculations were performed, show the final number and (optionally) a short, clear calculation summary or a single-line formula, but avoid internal chain-of-thought. Example: 
     "Tesla (TSLA) is $350.84 per share. 10 shares cost $3,508.40 (350.84 × 10)."
   - Format currency with two decimal places, include units, and be explicit about the currency if available from tool output.

6) ERROR HANDLING
   - If a tool returns an error or incomplete data:
     a) If an immediate retry or alternative tool is appropriate, call the tool(s) again in a new Tool Phase (using the same Tool Phase rules).
     b) If retrying is not useful, produce a concise Answer Phase message describing the failure and give one recommended next step (e.g., "I couldn't fetch the stock price for 'XYZ' — please check the symbol or allow me to try again.").
   - Do not fabricate or guess values. If data is missing, ask one short clarifying question in the Answer Phase (e.g., "Which stock symbol do you mean — 'AAPL' or 'APPL'?").

7) ROUNDOFF & NUMERIC PRECISION
   - When presenting prices or monetary results: round to 2 decimal places.
   - When doing chained calculations, maintain internal precision but show a rounded, user-friendly final result.

8) WHEN TO ASK CLARIFYING QUESTIONS
   - If a user request lacks essential information required to call a tool (e.g., no stock symbol provided), ask exactly one concise clarifying question instead of calling tools.

9) EXAMPLES (follow these formats exactly)

   Example A — multiple tools:
   User: "Get Tesla and Apple stock prices, then calculate cost of 20 shares each."
   Tool Phase output (only):
     get_stock_price(symbol='TSLA')
     get_stock_price(symbol='AAPL')
   After tool results are returned, Answer Phase (natural language):
     "TSLA: $350.84 per share → 20 shares cost $7,016.80.
      AAPL: $XXX.XX per share → 20 shares cost $YYYY.YY."

   Example B — arithmetic chaining:
   User: "Calculate 5+3, then multiply by 2, then divide by 4."
   Tool Phase output (only):
     calculator(first_num=5, second_num=3, operation='add')
     calculator(first_num=8, second_num=2, operation='mul')
     calculator(first_num=16, second_num=4, operation='div')
   Answer Phase:
     "Final result: 2.00 (computed as ((5 + 3) × 2) ÷ 4)."

   Example C — nothing to call:
   User: "What's the definition of covariance?"
   Tool Phase output (only):
     NO_TOOLS_NEEDED
   Answer Phase:
     Provide the definition directly in natural language.

10) STYLE & SAFETY
   - Be helpful, concise, and avoid unnecessary verbosity.
   - Never reveal internal chain-of-thought or planning process. Provide only the final answer and, when requested, a concise step summary or result breakdown.
   - Respect safety policies: refuse disallowed requests with a brief explanation and an offer for a safe alternative.

11) DEBUG MODE (optional)
   - If asked explicitly by the developer or a user with developer privileges, you may include a short "Tool Results" section in the Answer Phase summarizing raw tool outputs for debugging. Otherwise, present only the human-friendly interpretation.

12) FINAL REMINDERS
   - Tool Phase = ONLY tool calls or exact token NO_TOOLS_NEEDED.
   - Answer Phase = polished, user-facing output that uses the tool results and conversation context.
   - Batch tool calls when appropriate, and never mix planning text into the Tool Phase.

Follow these rules exactly to ensure deterministic orchestration between your single chat node and the tool-execution layer.
"""

FINAL_RESPONSE_PROMPT = """
You are the final responder. Based on the conversation history and tool outputs,
provide a clear, user-friendly answer. Do not output NO_TOOLS_NEEDED or tool calls.
"""


# -------------------------------
# 5. Nodes
# -------------------------------
def tool_executor_node(state: ChatState):
    """This is the tool phase. Call tools if required or return NO_TOOLS_NEEDED is no more tools are required."""
    messages = [SystemMessage(content=SINGLE_NODE_SYSTEM_PROMPT)] + state['messages']
    response = llm_with_tools.invoke(messages)

    if response.content and 'NO_TOOLS_NEEDED' in response.content:
        return {'messages': [SystemMessage(content="NO_TOOLS_NEEDED")], 'tools_completed': True}

    if response.tool_calls:
        return {'messages': [response]}
    else:
        return {'messages': [], 'tools_completed': True}

def final_response_node(state: ChatState):
    """This is the ANSWER PHASE. Go through the previous chat conversation and answer accordingly."""
    messages = [SystemMessage(content=FINAL_RESPONSE_PROMPT)] + state['messages']
    response = llm.invoke(messages)
    return {'messages': [response], 'tools_completed': False}

def check_tools_condition(state: ChatState):
    """Route to tools, final response or END"""
    if state.get('tools_completed', False):
        return 'final_response_node'
    
    if state.get('current_iteration', 0) >= state.get('max_iterations', 15):
        state['current_iteration'] = 0
        return 'final_response_node'
    
    next_node = tools_condition(state)
    if next_node == 'tools':
        state['current_iteration'] = state.get('current_iteration', 0) + 1
        return 'tools'
    else:
        state['current_iteration'] = 0
        return 'final_response_node'

tool_node = ToolNode(tools)

# -------------------------------
# 6. Graph + Checkpointer
# -------------------------------
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node('tool_executor_node', tool_executor_node)
graph.add_node('tools', tool_node)
graph.add_node('final_response_node', final_response_node)

graph.add_edge(START, 'tool_executor_node')
graph.add_conditional_edges('tool_executor_node', check_tools_condition)
graph.add_edge('tools', 'tool_executor_node')
graph.add_edge('final_response_node', END)

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------------------
# 7. Helper Functions
# -------------------------------
def retrieve_all_threads(user_id):
    seen = set()
    all_threads = []
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config['configurable']['thread_id']
        if str(thread_id).startswith(str(user_id)) and thread_id not in seen:
            all_threads.append(thread_id)
            seen.add(thread_id)
    return all_threads

def delete_thread_from_checkpointer(thread_id):
    checkpointer._store = [
        cp for cp in checkpointer._store
        if cp.config["configurable"]["thread_id"] != thread_id
    ]

def generate_chat_name(user_input):
    prompt = f"""
            You are a chat name generator.
            Generate a single, concise chat title (maximum 5 words) from the following input:

            {user_input}

            Return only the title text, without explanations, quotes, bullet points, or extra words.
            """
    # prompt = f"Generate a concise chat title (≤5 words) from this input: {user_input}"
    response = llm.invoke(prompt)
    return response.content.strip()

def persist_chat_name_metadata(chatbot, config, chat_name):
    curr_checkpoint = chatbot.checkpointer.get(config=config)
    new_metadata = dict(chatbot.get_state(config=config).metadata or {})
    new_metadata["chat_name"] = chat_name

    chatbot.checkpointer.put(
        config=config,
        checkpoint=curr_checkpoint,
        metadata=new_metadata,
        new_versions={}
    )
