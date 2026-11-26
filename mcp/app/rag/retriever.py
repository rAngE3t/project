from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_retriever():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory="vector_db",
        embedding_function=embeddings
    )

    return db.as_retriever(
        search_kwargs={"k": 5}
    )

def retrieve_documents(question):

    retriever = get_retriever()

    documents = retriever.invoke(question)

    return documents

