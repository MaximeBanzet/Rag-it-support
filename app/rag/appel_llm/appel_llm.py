def appel_llm(llm, retriever, prompt, query):
    """
    Calls the LLM with the given query using the specified retriever and prompt.

    Parameters:
    llm: The language model to use.
    retriever: The retriever to fetch relevant documents.
    prompt: The prompt template to use.
    query: The query string to process.

    Returns:
    The response from the LLM.
    """

    documents = retriever.invoke(query)

    context = "\n\n".join(doc.page_content for doc in documents)

    messages = prompt.invoke(
        {
            "context" :context, 
            "query" :query
            })

    response = llm.invoke(messages)
    return response.content