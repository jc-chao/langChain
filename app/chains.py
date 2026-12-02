from datetime import datetime

# langchain used here: `create_agent` builds a ready-made "agent loop" for us:
# call the LLM -> if it asks for a tool, run the tool -> feed the result back
# -> repeat until the LLM gives a final answer. Without LangChain you would
# write that loop, the tool-call parsing, and the message bookkeeping yourself.
from langchain.agents import create_agent

# langchain used here: an output parser turns the LLM's raw message object
# (AIMessage) into a plain Python string, so the chain's output is easy to return.
from langchain_core.output_parsers import StrOutputParser

# langchain used here: ChatPromptTemplate is a reusable prompt with {placeholders}.
# It turns your input dict, e.g. {"message": "hi"}, into a list of chat messages
# (system + user) in the format any chat model understands.
from langchain_core.prompts import ChatPromptTemplate

# langchain used here: the @tool decorator turns a normal Python function into
# a "tool" the LLM can call. LangChain reads the function name, type hints and
# docstring and generates the JSON schema the model needs to know the tool exists.
from langchain_core.tools import tool

# langchain used here: ChatGoogleGenerativeAI is LangChain's wrapper around the
# Gemini API. Every LangChain chat model (OpenAI, Anthropic, Gemini, ...) shares
# the same interface (.invoke, .ainvoke, .astream, .with_structured_output ...),
# so you could swap providers by changing only this import and the lines below.
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings
from app.schemas import StructuredSummary

# langchain used here: this one `llm` object is the "engine" reused by all three
# patterns below (simple chain, structured output, agent).
llm = ChatGoogleGenerativeAI(
    model=settings.default_model,
    google_api_key=settings.google_api_key,
)

# --- 1. Simple LCEL Chain ---
# langchain used here: the prompt template defines the conversation shape once.
# "{message}" is filled in at request time from the dict passed to .invoke().
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful backend assistant."),
    ("user", "{message}"),
])

# langchain used here: LCEL (LangChain Expression Language). The `|` operator
# pipes components together like a Unix pipeline:
#
#   {"message": "hi"}
#        |  chat_prompt        -> [SystemMessage, HumanMessage]
#        |  llm                -> AIMessage(content="Hello!")
#        |  StrOutputParser()  -> "Hello!"
#
# The result `chat_chain` is a "Runnable", so it automatically gets
# .invoke / .ainvoke (sync/async) and .stream / .astream (token streaming)
# for free. main.py uses both .ainvoke and .astream on this same chain.
chat_chain = chat_prompt | llm | StrOutputParser()

# --- 2. Structured Output Chain ---
summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize the requested topic accurately."),
    ("user", "{topic}"),
])

# langchain used here: .with_structured_output(StructuredSummary) makes the LLM
# return a validated Pydantic object instead of free text. LangChain converts
# the Pydantic class into a schema, tells Gemini to answer in that shape, and
# parses/validates the reply. Without it you'd have to prompt for JSON, then
# json.loads() and validate it yourself (and handle when the model gets it wrong).
#
#   {"topic": "FastAPI"} | summary_prompt | llm(structured) -> StructuredSummary(title=..., bullets=[...])
structured_chain = summary_prompt | llm.with_structured_output(StructuredSummary)


# --- 3. Tool-Calling Agent ---
# langchain used here: @tool exposes this function to the LLM. The docstring
# becomes the tool description, so the model knows *when* to call it.
@tool
def get_server_time() -> str:
    """Get the current server date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# langchain used here: create_agent wires the llm + tools + system prompt into a
# loop. Visually, one /agent request looks like:
#
#   user: "What time is it?"
#     -> llm decides: call get_server_time()
#     -> LangChain runs the Python function, gets "2026-12-02 13:49:00"
#     -> llm sees the tool result, writes: "It's 1:49 PM."
#     -> loop ends (no more tool calls)
#
# The agent's state is a list of messages; it returns all of them, and the
# last one is the final answer (see main.py /agent).
agent = create_agent(
    model=llm,
    tools=[get_server_time],
    system_prompt="You are an assistant with access to server tools.",
)
