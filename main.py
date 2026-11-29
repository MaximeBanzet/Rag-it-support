from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from rag.pinecone_retriever.pinecone_retriever import PineconeRetriever
import os
from pinecone import Pinecone

if __name__ == "__main__":

    load_dotenv()
    # 1. Initialiser le LLM Groq
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    # 2. Initialiser le modèle d'embedding
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3"
    )

    #3. récupèrer index pinecone

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = "rag-it-support"
    index = pc.Index(index_name)

    retriever = PineconeRetriever(
    index=index,
    embeddings=embeddings,
    top_k=5
)

