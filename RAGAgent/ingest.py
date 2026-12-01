from dotenv import load_dotenv
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# Setting the Embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Loading the Document and Splitting into Chunks
documents = []

with pymupdf.open("Griffiths.pdf") as pdf:
    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text().strip()

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": "Griffiths.pdf", "page": page_number}
                )
            )

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

# Storing the Chunks in ChromaDB
vector_store = Chroma(
    collection_name="griffiths_book",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
    collection_metadata = {"hnsw:space": "cosine"},
    relevance_score_fn = lambda distance: 1 - distance / 2,
)

ids = [f"griffiths-{i}" for i in range(len(chunks))]
vector_store.add_documents(documents=chunks, ids=ids)