from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

# langchain used here: main.py itself only does web/HTTP work (FastAPI). All the
# LangChain objects are built in chains.py and imported here. This keeps the
# split clean: FastAPI = how requests come in, LangChain = how the LLM is called.
from app.chains import agent, chat_chain, structured_chain
from app.schemas import (
    ChatRequest,
    ChatResponse,
    StructuredSummary,
    SummaryRequest,
)

app = FastAPI(title="LangChain + FastAPI Boilerplate")


@app.get("/health")
async def health():
    # No LangChain here: a plain health check that never calls the LLM.
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        # langchain used here: .ainvoke() runs the whole LCEL pipeline
        # (prompt -> llm -> StrOutputParser) asynchronously and returns the final
        # string. Every LangChain Runnable has .ainvoke, so FastAPI's async
        # endpoint doesn't block while waiting on Gemini.
        reply = await chat_chain.ainvoke({"message": req.message})
        return ChatResponse(reply=reply)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    async def token_generator():
        # langchain used here: .astream() runs the *same* chain as /chat, but
        # yields the answer piece by piece as Gemini generates it. LangChain
        # passes the stream through the prompt, llm and parser for you, so each
        # `chunk` is already a plain string ready to send to the client.
        async for chunk in chat_chain.astream({"message": req.message}):
            yield chunk

    return StreamingResponse(token_generator(), media_type="text/plain")


@app.post("/summarize", response_model=StructuredSummary)
async def summarize(req: SummaryRequest):
    try:
        # langchain used here: because structured_chain ends with
        # .with_structured_output(StructuredSummary), the result is already a
        # validated Pydantic object, so FastAPI can return it as JSON directly.
        return await structured_chain.ainvoke({"topic": req.topic})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent", response_model=ChatResponse)
async def run_agent(req: ChatRequest):
    try:
        # langchain used here: an agent takes and returns a *state* dict with a
        # "messages" list (not a single string like the chains above). LangChain
        # runs the LLM <-> tool loop until the model stops calling tools.
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": req.message}]}
        )
        # langchain used here: result["messages"] holds the full history
        # (user msg, AI tool call, tool result, final AI answer). The last one is
        # the answer. `.text` is a LangChain message helper that flattens
        # Gemini 3's list-of-blocks content into a plain string.
        final_message = result["messages"][-1].text
        return ChatResponse(reply=final_message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
