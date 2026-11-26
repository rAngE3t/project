from services.gemini import ask_gemini
from rag.retriever import retrieve_documents


def answer_question(question):

    documents = retrieve_documents(question)

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
You are a visa and immigration assistant.

Answer ONLY using the provided context.

If the answer is not present in the context,
say that the information was not found.

Question:
{question}

Context:
{context}
"""

    return ask_gemini(prompt)

