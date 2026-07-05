from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_chain import build_rag_chain, query, get_vectorstore_stats

app = FastAPI(title="MediQuery API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("🔗 Loading RAG chain...")
chain, retriever = build_rag_chain()
print("✅ RAG chain ready!")

class ChatRequest(BaseModel):
    question: str

class SourceItem(BaseModel):
    source: str
    page: str
    snippet: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]

@app.get("/")
def root():
    return {"status": "MediQuery API is running 🏥"}

@app.get("/health")
def health():
    return {"status": "ok", **get_vectorstore_stats()}

@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    answer, sources = query(chain, retriever, req.question)
    return ChatResponse(
        answer=answer,
        sources=[SourceItem(source=s["source"], page=str(s["page"]), snippet=s["snippet"]) for s in sources]
    )
