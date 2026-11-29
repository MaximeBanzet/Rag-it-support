import os
from pinecone import Pinecone, ServerlessSpec
from FlagEmbedding import BGEM3FlagModel
from pathlib import Path
from app.pinecone.add_vector.add_vector import add_vector
from app.pinecone.document.Document import Document
from app.pinecone.chunk_text.chunk_text import chunk_text
from app.pinecone.read_pdf.read_pdf import read_pdf


pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "rag-it-support"
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)


if not pc.has_index(index_name):

    pc.create_index(
        name=index_name,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

# 4. Récupérer l'index
index = pc.Index(index_name)

folder = Path("documents")

paths = [str(path) for path in folder.iterdir() if path.is_file()]

pdfs_str = []
for path in paths:
    pdf_str = read_pdf(path)
    pdf_title = path
    pdfs_str.append({"title": pdf_title, "content": pdf_str})


chunks = []

for pdf_str in pdfs_str:
    compteur_chunk = 1
    pdf_chunk = chunk_text(pdf_str["content"])
    for chunk in pdf_chunk:
        chunk_title = f"{pdf_str['title']} - Chunk {compteur_chunk}"
        chunks.append({"title": chunk_title, "content": chunk})
        compteur_chunk += 1

documents = []
for chunk in chunks: 
    document = Document(chunk["title"], chunk["content"])
    document.embedd_text(model)
    documents.append(document)

for document in documents:
    add_vector(document, index)


