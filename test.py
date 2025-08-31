import os
import getpass
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_astradb import AstraDBVectorStore

load_dotenv()

ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN") 
ASTRA_DB_NAMESPACE = None

if not os.environ.get("GOOGLE_API_KEY"):
    print("Google API key not found in environment variables.")
    api_key = getpass.getpass("Enter your Google Gemini API key (input will be hidden): ")
    os.environ["GOOGLE_API_KEY"] = api_key
    print("API key set successfully!")
else:
    print("Using Google API key from environment variables.")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.environ.get("GOOGLE_API_KEY"),
    request_options={"timeout": 60}
)

print("Testing Google Gemini embeddings...")
try:
    test_embedding = embeddings.embed_query("Hello world test")
    print(f"✓ Embeddings working! Dimension: {len(test_embedding)}")
except Exception as e:
    print(f"Embedding test failed: {e}")
    exit(1)

print("Creating AstraDB Vector Store...")
vector_store = AstraDBVectorStore(
    embedding=embeddings,
    api_endpoint=ASTRA_DB_API_ENDPOINT,
    collection_name="astra_vector_langchain",
    token=ASTRA_DB_APPLICATION_TOKEN,
    namespace=ASTRA_DB_NAMESPACE,
)

print("AstraDB Vector Store initialized successfully!")

try:
    texts = ["This is a test document for AstraDB vector store."]
    metadatas = [{"source": "test2"}]
    vector_store.add_texts(texts, metadatas)
    print("Successfully added test document to vector store!")
    results = vector_store.similarity_search("test document", k=1)
    print(f"Search results: {len(results)} documents found")
    for doc in results:
        print(f"Content: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")
except Exception as e:
    print(f"Error testing vector store: {e}")