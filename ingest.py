import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ── Load environment variables ──────────────────────────────────────────────
load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR       = "./data"           # drop your PDFs here
VECTORSTORE_DIR = "./vectorstore"   # chroma will persist here

# ── Chunking config ──────────────────────────────────────────────────────────
CHUNK_SIZE    = 1200  # characters per chunk
CHUNK_OVERLAP = 200   # overlap between consecutive chunks


def load_documents():
    """Load all PDFs from the data/ directory."""
    print("📄 Loading PDFs from ./data ...")
    loader = PyPDFDirectoryLoader(DATA_DIR)
    documents = loader.load()
    print(f"   ✅ Loaded {len(documents)} page(s) from PDFs")
    return documents


def split_documents(documents):
    """Split documents into smaller chunks."""
    print("✂️  Splitting documents into chunks ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks")
    return chunks


def embed_and_store(chunks):
    """Embed chunks using HuggingFace and store in ChromaDB."""
    print("🧠 Loading embedding model (all-MiniLM-L6-v2) ...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("💾 Storing embeddings in ChromaDB ...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTORSTORE_DIR,
    )
    print(f"   ✅ Vectorstore saved to {VECTORSTORE_DIR}")
    return vectorstore


def main():
    # Check if data directory has PDFs
    pdfs = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    if not pdfs:
        print("⚠️  No PDFs found in ./data — please add some PDFs and rerun.")
        return

    print(f"📂 Found {len(pdfs)} PDF(s): {pdfs}\n")

    documents = load_documents()
    chunks    = split_documents(documents)
    embed_and_store(chunks)

    print("\n🎉 Ingestion complete! You can now run the app with: streamlit run app.py")


if __name__ == "__main__":
    main()