
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

from config import KNOWLEDGE_FILE, CHROMA_DIR, EMBEDDING_MODEL, logger


def build_vectorstore() -> Chroma:

    # Load the document
    loader = TextLoader(KNOWLEDGE_FILE)
    documents = loader.load()

    # Split the data into parts
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # Import a model that turns the data into vectors
    embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)

    # Create the vector database
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DIR,
    )

    logger.info("Stored %d chunks in vector database at '%s'", len(chunks), CHROMA_DIR)
    return vectorstore


if __name__ == "__main__":
    build_vectorstore()
    print("Vector database built successfully.")