from pathlib import Path
import fitz

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


DATA_DIR = Path("data/visa/uae")
VECTOR_DIR = "vector_db"


def load_pdfs():

    documents = []

    for pdf_file in DATA_DIR.glob("*.pdf"):

        pdf = fitz.open(pdf_file)

        text = ""

        for page in pdf:
            text += page.get_text()

        documents.append({
            "text": text,
            "source": pdf_file.name
        })

    return documents

def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for document in documents:

        split_texts = splitter.split_text(
            document["text"]
        )

        for text in split_texts:

            chunks.append({
                "text": text,
                "source": document["source"]
            })

    return chunks

def create_vector_database(chunks):

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [chunk["text"] for chunk in chunks]

    metadatas = [
        {
            "source": chunk["source"],
            "country": "uae",
            "category": "visa"
        }
        for chunk in chunks
    ]

    db = Chroma.from_texts(
        texts=texts,
        embedding=embedding_model,
        metadatas=metadatas,
        persist_directory=VECTOR_DIR
    )

    return db

if __name__ == "__main__":

    documents = load_pdfs()

    chunks = create_chunks(documents)

    create_vector_database(chunks)

    print("Vector database created successfully.")