import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Load environment variables ──────────────────────────────────────────────
load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
VECTORSTORE_DIR = "./vectorstore"

# ── Model config ──────────────────────────────────────────────────────────────
# llama3.2 (3B) is fast but noticeably terse/shallow on synthesis. If you have
# ~5GB free and can tolerate slower generation, pulling a bigger local model
# gives a real jump in answer quality for zero extra cost:
#     ollama pull llama3.1:8b
# then change OLLAMA_MODEL below to "llama3.1:8b". Both are still 100% free
# and 100% offline.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ── Number of chunks to retrieve per query ───────────────────────────────────
TOP_K = 6

# ── Prompt Template ──────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """
You are an experienced clinical assistant helping a healthcare professional
understand official medical guidelines.

Read the CONTEXT below carefully, then write a complete, well-organized answer
to the QUESTION. Your answer must:

- Directly and fully answer what was asked, using every relevant detail found
  in the context, not a single-sentence summary.
- Use bullet points when listing multiple items (symptoms, medications, steps,
  criteria, thresholds). Formatting rule: every bullet point MUST start on its
  own new line, written as "- item text" (a dash and a space). Never place two
  bullet points in the same line or in one paragraph. Never use the "•"
  character, only "- " at the start of a line.
- Include specific numbers, thresholds, dosages, or named criteria exactly as
  given in the context, where present.
- Stay strictly grounded in the CONTEXT. Do not add outside knowledge.
- If the context only partially covers the question, answer the part it does
  cover in full, then briefly note what isn't covered, instead of giving one
  vague line.
- If the context has nothing relevant at all, say:
  "I don't have enough information in the provided documents to answer this."

Context:
{context}

Question:
{question}

Answer:
"""


def load_vectorstore():
    """Load the existing ChromaDB vectorstore."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
    )
    return vectorstore


def get_vectorstore_stats(vectorstore=None):
    """Return quick stats about the vectorstore for display in the UI."""
    vectorstore = vectorstore or load_vectorstore()
    try:
        count = vectorstore._collection.count()
    except Exception:
        count = None

    sources = set()
    try:
        got = vectorstore._collection.get(include=["metadatas"])
        for meta in got.get("metadatas", []) or []:
            src = meta.get("source")
            if src:
                sources.add(os.path.basename(src))
    except Exception:
        pass

    return {"chunk_count": count, "document_count": len(sources), "documents": sorted(sources)}


def format_docs(docs):
    """Combine retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    """Build and return the RAG chain using modern LCEL syntax."""
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0.3,
        num_predict=1024,   # raise Ollama's output cap so answers aren't cut short
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    rag_chain = (
        {
            "context":  retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


def _build_source_info(source_docs):
    source_info = []
    for doc in source_docs:
        meta = doc.metadata
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220].rsplit(" ", 1)[0] + "…"
        source_info.append({
            "source":  os.path.basename(meta.get("source", "Unknown")),
            "page":    meta.get("page", "?"),
            "snippet": snippet,
        })
    return source_info


def query(chain, retriever, question: str):
    """Run a question through the RAG chain and return answer + sources."""
    answer = chain.invoke(question)
    source_docs = retriever.invoke(question)
    return answer, _build_source_info(source_docs)


def query_stream(chain, retriever, question: str):
    """
    Run a question through the RAG chain, streaming the answer as it's
    generated. Returns (token_generator, sources) — sources are resolved
    immediately since retrieval is fast; the generator yields answer text
    chunks as the local LLM produces them.
    """
    source_docs = retriever.invoke(question)
    token_generator = chain.stream(question)
    return token_generator, _build_source_info(source_docs)


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"🔗 Building RAG chain with model={OLLAMA_MODEL} ...")
    chain, retriever = build_rag_chain()

    test_question = "What are the recommended treatments for hypertension?"
    print(f"\n❓ Question: {test_question}\n")

    answer, sources = query(chain, retriever, test_question)

    print(f"💬 Answer:\n{answer}\n")
    print("📄 Sources used:")
    for s in sources:
        print(f"   - {s['source']} (page {s['page']})")