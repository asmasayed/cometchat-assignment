import os
from app.data_loader import load_and_chunk_documents
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_DIR= "./chroma_db"
KB_DIR= os.path.join(os.path.dirname(__file__), "../knowledge-base")

def initialize_vector_store(kb_dir_path:str=KB_DIR):
    """
    Ingests documents and creates a local Chroma vector database.
    """
    print("Loading and chunking documents...")
    docs=load_and_chunk_documents(kb_dir_path)

    print("Initializing embedding model...")
    embeddings=get_embeddings()

    print(f"Embedding and saving {len(docs)} chunks to {DB_DIR}...")
    # Create and persist the Chroma database locally
    vectorstore=Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print("Vector store initialization complete!")
    return vectorstore

def get_embeddings():
    """
    Loads a local open-source embedding model from HuggingFace.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_retriever():
    """
    Returns a configured retriever that filters out unsafe/legacy content.
    """
    embeddings=get_embeddings()
    vectorstore=Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
        )

    # We use ChromaDB's native metadata filtering to guarantee the LLM NEVER sees superseded or internal documents.
    retriever=vectorstore.as_retriever(
        search_kwargs={
            "k":4,  # Return top 4 most relevant chunks
            "filter": {
                "$and":[
                    {"status": "active"},
                    {"audience": "customer"}
                ]
            }
        }
    )
    return retriever

if __name__ == "__main__":
    # 1. Build the initial database
    # initialize_vector_store()
    print("Skipping creating chromadb")
    
    # 2. Test the retriever to ensure our filters and chunking worked
    print("\nTesting retriever with a sample query...")
    retriever=get_retriever()
    results=retriever.invoke("What is the return policy for international orders?")
    
    print("\n--- Top Retrieved Chunks ---")
    for i, res in enumerate(results):
        source = res.metadata.get('source', 'Unknown')
        heading = res.metadata.get('Heading 1', 'No Heading')
        print(f"{i+1}. Source: {source} | Heading: {heading}")