from pydantic import BaseModel, Field

# These are plain Pydantic models (not LangChain). Most are only used by FastAPI
# to validate request/response JSON. StructuredSummary is the exception: see below.


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


class SummaryRequest(BaseModel):
    topic: str


# langchain used here: this class is passed to llm.with_structured_output() in
# chains.py. LangChain converts it into a schema for Gemini, and the Field
# descriptions below are sent to the model as instructions ("Clean title",
# "3 concise takeaways"). So editing these descriptions changes the LLM's output.
# The same class is then reused as FastAPI's response_model in main.py.
class StructuredSummary(BaseModel):
    title: str = Field(description="Clean title")
    bullets: list[str] = Field(description="3 concise takeaways")
