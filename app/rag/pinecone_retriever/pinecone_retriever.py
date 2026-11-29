from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from pydantic import ConfigDict
from typing import Any


class PineconeRetriever(BaseRetriever):
    index: Any
    embeddings: Any
    top_k: int = 5

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager=None):
        # 1. Générer l'embedding de la question
        vector = self.embeddings.embed_query(query)

        # 2. Interroger Pinecone
        results = self.index.query(
            vector=vector,
            top_k=self.top_k,
            include_metadata=True
        )

        # 3. Transformer les résultats en Documents
        documents = []

        for match in results.matches:
            metadata = dict(match.metadata or {})

            documents.append(
                Document(
                    page_content=metadata.pop("text", ""),
                    metadata={
                        **metadata,
                        "id": match.id,
                        "score": match.score
                    }
                )
            )

        return documents