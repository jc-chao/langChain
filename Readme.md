# LangChain + FastAPI Boilerplate

A small FastAPI service backed by Google Gemini (via LangChain). It has four example endpoints:

| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | Health check |
| `/chat` | POST | Simple LCEL chain (prompt → LLM → string) |
| `/chat/stream` | POST | Same chain, streamed as plain text |
| `/summarize` | POST | Structured output (`title` + `bullets`) |
| `/agent` | POST | Tool-calling agent with a `get_server_time` tool |

## Architecture

FastAPI (`main.py`) handles HTTP. Everything inside the **LangChain** box (`chains.py`) is where LangChain is used. All three patterns share one Gemini chat model.

```mermaid
flowchart LR
    client([Client / curl])

    subgraph fastapi["FastAPI — app/main.py"]
        health["GET /health"]
        chat["POST /chat<br/>.ainvoke()"]
        stream["POST /chat/stream<br/>.astream()"]
        summarize["POST /summarize<br/>.ainvoke()"]
        agentEp["POST /agent<br/>.ainvoke()"]
    end

    subgraph lc["LangChain — app/chains.py"]
        direction LR

        subgraph c1["1 · LCEL chain: chat_chain"]
            direction LR
            p1["ChatPromptTemplate<br/>system + {message}"] --> l1["llm"] --> sp["StrOutputParser"]
        end

        subgraph c2["2 · Structured output: structured_chain"]
            direction LR
            p2["ChatPromptTemplate<br/>system + {topic}"] --> l2["llm.with_structured_output<br/>(StructuredSummary)"]
        end

        subgraph c3["3 · Agent: create_agent"]
            direction LR
            l3["llm"] -- "tool call" --> tool["@tool<br/>get_server_time()"]
            tool -- "tool result" --> l3
        end

        llm[["ChatGoogleGenerativeAI<br/>(shared llm)"]]
    end

    schema["schemas.py<br/>StructuredSummary (Pydantic)"]
    config["config.py + .env<br/>API key, model name"]
    gemini[(Google Gemini API)]

    client --> fastapi
    chat --> c1
    stream --> c1
    summarize --> c2
    agentEp --> c3

    l1 -.uses.-> llm
    l2 -.uses.-> llm
    l3 -.uses.-> llm
    schema -.schema.-> l2
    config -.settings.-> llm
    llm <--> gemini
```

What comes back from each path:

| Path | Input | LangChain pipeline | Output to client |
|---|---|---|---|
| `/chat` | `{"message"}` | prompt → llm → `StrOutputParser` | `{"reply": "..."}` |
| `/chat/stream` | `{"message"}` | same chain, streamed chunk by chunk | plain-text stream |
| `/summarize` | `{"topic"}` | prompt → llm with structured output | `{"title", "bullets"}` |
| `/agent` | `{"message"}` | llm ⇄ tools loop until a final answer | `{"reply": messages[-1].text}` |

## Prerequisites

- Python 3.11+ (tested on 3.14)
- A Google AI Studio API key: https://aistudio.google.com/apikey

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# then edit .env and set GOOGLE_API_KEY=...
```

### Configuration (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | yes | — | Your Google AI Studio API key |
| `DEFAULT_MODEL` | no | `gemini-3.5-flash-lite` | Gemini model name |

## Run

From the project root (the folder containing `app/`):

```bash
uvicorn app.main:app --reload
```

The server starts at http://127.0.0.1:8000. Interactive API docs are at http://127.0.0.1:8000/docs.

## Try it

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Say hi in 3 words"}'

curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Count to 5"}'

curl -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"topic": "FastAPI"}'

curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"message": "What time is it on the server?"}'
```

## Project structure

```
app/
  main.py      # FastAPI app and routes
  chains.py    # LLM, chains, and agent definitions
  schemas.py   # Pydantic request/response models
  config.py    # Settings loaded from .env
requirements.txt
.env.example
```

## Troubleshooting

- **`404 NOT_FOUND ... model is no longer available`**: Google retired that model. Set `DEFAULT_MODEL` in `.env` to a current model, such as the one named in the error message.
- **`Field required ... google_api_key`**: `.env` is missing, or you started `uvicorn` from a different directory. Run it from the project root.
