# 🩺 MediQuery

MediQuery is a local, offline AI assistant that answers medical questions by reading and reasoning over your own reference documents, not by guessing from general training data. You feed it PDFs (clinical guidelines, WHO documents, research papers, whatever you want it grounded in), it builds a searchable index out of them, and every answer it gives you points back to the exact page it came from.

It runs entirely on your own machine through [Ollama](https://ollama.com). No API key, no per-query cost, no data ever leaves your computer.

## Why this exists

Most chatbots answer from whatever they memorized during training, which means they can be confidently wrong, and you have no way to check their work. MediQuery takes a different approach called **Retrieval-Augmented Generation (RAG)**: instead of asking the model to recall facts from memory, it first searches your actual documents for the relevant passages, hands those passages to the model as context, and asks it to answer using only that material. If the documents don't cover something, it's supposed to tell you that instead of making something up.

That's the whole idea in one sentence: **search first, then answer, and always show your work.**

## How it works, step by step

1. **Ingestion** (`ingest.py`): your PDFs get split into overlapping chunks of text (roughly 1,200 characters each), because feeding an entire document to a language model at once is both wasteful and imprecise. Each chunk gets converted into a vector embedding, essentially a numerical fingerprint of its meaning, using a small local embedding model. Those vectors get stored in a local database (ChromaDB).

2. **Retrieval** (`rag_chain.py`): when you ask a question, MediQuery turns your question into the same kind of vector and searches the database for the chunks whose meaning is closest to it. This is what "grounds" the answer, the model only ever sees the handful of passages that are actually relevant to what you asked.

3. **Generation**: those retrieved passages get inserted into a prompt template along with your question, and the local LLM (Llama 3.2 by default, running through Ollama) writes an answer using only that context. The answer streams back to you token by token as it's generated.

4. **Source display**: alongside the answer, you get the exact source document and page number for every passage that contributed to it, so you can go verify it yourself rather than taking the model's word for it.

## Features

- **Fully local RAG pipeline**: PDF → chunks → embeddings → vector search → grounded answer, with nothing sent to any external server.
- **Streaming responses**: answers appear as they're generated instead of you staring at a blank spinner.
- **Source citations**: every answer links back to the specific document and page it drew from.
- **Multi-conversation history**: past chats are saved in the sidebar, you can reopen or delete any of them individually, or clear everything at once.
- **Regenerate**: not happy with an answer, hit regenerate and it runs the question again.
- **Swappable model**: change the underlying LLM with one environment variable, no code edits needed.

## Tech stack, and why each piece was chosen

| Layer | Tool | Why |
|---|---|---|
| LLM | Llama 3.2, via Ollama | Free, runs entirely locally, no API costs |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Small, fast, good enough quality for semantic search, and also runs locally |
| Vector store | ChromaDB | Lightweight, file-based, no separate database server to manage |
| Orchestration | LangChain (LCEL) | Handles the retrieval → prompt → LLM pipeline without hand-rolling the plumbing |
| UI | Streamlit | Lets a Python-only project have a real chat interface without writing any frontend code |
| API (optional) | FastAPI | For anyone who wants to call MediQuery from another app instead of the Streamlit UI |

## Getting started

### What you'll need first

- **Python 3.11 or newer.** Check with `python3 --version`.
- **Ollama**, the tool that actually runs the local language model. Download it from [ollama.com](https://ollama.com) if you don't have it. Once installed, it needs to be running in the background before MediQuery can generate any answers, more on that below.

### 1. Get the code

```bash
git clone https://github.com/PuchalapalliSathvic/MediQuery.git
cd MediQuery
```

### 2. Set up a virtual environment

This keeps MediQuery's dependencies separate from anything else on your system, so installing its packages can't accidentally break some other Python project you have.

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows, use: venv\Scripts\activate
```

You'll know it worked if you see `(venv)` at the start of your terminal prompt.

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

This pulls in Streamlit, LangChain, ChromaDB, and everything else the project needs.

### 4. Start Ollama and pull a model

Ollama needs to actually be running before anything else will work. If you installed the desktop app, just open it, it runs quietly in the background. If you're on the CLI-only version, run this in a separate terminal window and leave it running:

```bash
ollama serve
```

Then pull the model MediQuery uses by default:

```bash
ollama pull llama3.2
```

This is a 3-billion-parameter model, small and fast, but not the most detailed writer. If you have the disk space (~5GB) and don't mind slower responses in exchange for noticeably more thorough answers, you can pull a bigger one instead:

```bash
ollama pull llama3.1:8b
```

(How to actually switch to it is covered in Configuration below.)

### 5. Add your reference documents

Drop whatever PDFs you want MediQuery grounded in into the `data/` folder. These are the only documents it will ever draw answers from.

### 6. Build the vector store

```bash
python ingest.py
```

This reads every PDF in `data/`, splits it into chunks, embeds them, and saves the result into a `vectorstore/` folder. You only need to re-run this when you add or change the source PDFs, not every time you use the app.

### 7. Run it

```bash
streamlit run app.py
```

This opens the chat interface in your browser, usually at `http://localhost:8501`.

### Optional: run it as an API instead

If you want to call MediQuery from some other application rather than using the Streamlit UI:

```bash
uvicorn api:app --reload --port 8000
```

This exposes a `POST /api/chat` endpoint that takes a question and returns an answer plus its sources as JSON.

## Configuration

By default MediQuery uses `llama3.2`. To use a different Ollama model without touching any code, set an environment variable before launching:

```bash
export OLLAMA_MODEL=llama3.1:8b
streamlit run app.py
```

Leave it unset and it falls back to `llama3.2`.

## Project structure

```
MediQuery/
├── app.py            # The Streamlit chat interface
├── api.py            # Optional FastAPI wrapper, same logic, different front door
├── ingest.py         # Turns PDFs into a searchable vector store
├── rag_chain.py       # The actual retrieval + prompt + LLM pipeline
├── data/              # Your source PDFs go here (not tracked in git)
├── vectorstore/        # Generated by ingest.py (not tracked in git)
├── requirements.txt
└── .streamlit/
    └── config.toml     # Forces a consistent light theme regardless of system dark mode
```

## Troubleshooting

**"could not connect to ollama server"**: Ollama isn't running. Open the desktop app, or run `ollama serve` in a separate terminal and leave it open.

**`ModuleNotFoundError` for something in `langchain_*`**: your virtual environment is missing a package, usually because it wasn't installed yet. Run `pip install -r requirements.txt` again with the venv active.

**Answers feel too short or vague**: this is a real limitation of small local models, not a bug. Try the `llama3.1:8b` model mentioned above for noticeably more detailed answers, at the cost of slower generation.

**Answers reference the wrong information, or nothing comes up**: check that `python ingest.py` actually ran successfully against the PDFs you expect it to have read, and that those PDFs are genuinely relevant to what you're asking.

## A note on scope

This is a personal and educational RAG project, not a medical device, and it hasn't been clinically validated. Answers should never be treated as a substitute for advice from an actual healthcare professional.

## License

MIT
