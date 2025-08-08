from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# Define the folder for the database and the source text file
VECTOR_DB_PATH = "chroma_db"
DATA_PATH = "hotel_info.txt"

def create_vector_db():
    """Creates a ChromaDB vector store from a text file."""
    # 1. Load the document
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    documents = loader.load()

    # 2. Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)

    # 3. Create embeddings
    # Using a popular, free, and local model
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Create and persist the vector store
    # This will save the database to the 'chroma_db' folder
    print("Creating and saving the vector database...")
    db = Chroma.from_documents(
        documents=texts,
        embedding=embedding_model,
        persist_directory=VECTOR_DB_PATH
    )
    print(f"Successfully created vector database at {VECTOR_DB_PATH}")

if __name__ == "__main__":
    create_vector_db()