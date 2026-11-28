def add_vector(document, index):

    """
    Adds a document vector to the specified Pinecone index.

    Args:
        document: The document object containing the ID, embedding, title, and content.
        index: The Pinecone index to which the vector should be added.
    """

    existing = index.fetch(ids=[document.id])

    if document.id in existing.vectors:
        print("vecteur déja présent")
        return

    index.upsert(vectors=[{
        "id": document.id,
        "values": document.embedding,
        "metadata": {
            "title": document.title,
            "content": document.content
        }
    }])