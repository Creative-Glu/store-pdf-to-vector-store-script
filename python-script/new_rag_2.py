import os
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.readers.file import PyMuPDFReader
from llama_index.llms.openai import OpenAI
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser import SimpleNodeParser
from pinecone import Pinecone, ServerlessSpec
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core import VectorStoreIndex
from llama_index.core.extractors import SummaryExtractor, QuestionsAnsweredExtractor, TitleExtractor, KeywordExtractor
from llama_index.core.ingestion import IngestionPipeline

# --- Configuration --- #

# Replace with your actual API keys and environment variables
OPENAI_API_KEY = ""  # Replace with your valid OpenAI API key from https://platform.openai.com/account/api-keys
PINECONE_API_KEY = ""
PINECONE_ENVIRONMENT = "us-east-1" # e.g., "us-west-2"
PINECONE_INDEX_NAME = ""

PDF_PATH = "/home/gammastack/Downloads/kevin.pdf"

# --- Initialize Services --- #

# Initialize OpenAI Embedding Model
embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
llm = OpenAI(model="gpt-3.5-turbo", api_key=OPENAI_API_KEY)

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)

# Create Pinecone index if it doesn't exist
# try:
#     pc.create_index(
#         name=PINECONE_INDEX_NAME,
#         dimension=1536, # Dimension for text-embedding-3-small
#         metric="cosine",
#         spec=ServerlessSpec(cloud=\'aws\', region=PINECONE_ENVIRONMENT) # Choose appropriate cloud and region
#     )
# except Exception as e:
#     if "already exists" in str(e):
#         print(f"Pinecone index \'{PINECONE_INDEX_NAME}\' already exists. Connecting to existing index.")
#     else:
#         raise e

pinecone_index = pc.Index(PINECONE_INDEX_NAME)

# --- Load and Process PDF --- #

def process_pdf_for_rag(pdf_path: str):
    print(f"Loading PDF from {pdf_path}...")
    loader = PyMuPDFReader()
    documents = loader.load(file_path=pdf_path)
    print(f"Loaded {len(documents)} documents (pages).")

    # Chunking using RecursiveCharacterTextSplitter
    # You can adjust chunk_size and chunk_overlap as needed
    text_splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=200,
    )
    
    # Define metadata extractors
    transformations = [
        text_splitter,
        SummaryExtractor(summaries=["self"], llm=llm), # Summarize the chunk itself
        QuestionsAnsweredExtractor(questions=3, llm=llm), # Extract 3 questions the chunk can answer
        TitleExtractor(nodes=5, llm=llm), # Extract title from the chunk
        KeywordExtractor(keywords=10, llm=llm), # Extract 10 keywords from the chunk
    ]

    # Create an ingestion pipeline with the defined transformations
    pipeline = IngestionPipeline(transformations=transformations)

    # Run the pipeline to get nodes with enriched metadata
    nodes = pipeline.run(documents=documents)
    print(f"Created {len(nodes)} chunks (nodes) with enriched metadata.")

    # Add custom metadata if needed (example: source file)
    for node in nodes:
        node.metadata["source_file"] = os.path.basename(pdf_path)

    # Store chunks in Pinecone
    print("Storing chunks in Pinecone...")
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Create an index from the nodes, which will embed and store them in Pinecone
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    print("Chunks successfully stored in Pinecone.")
    return index

# --- Main Execution --- #
if __name__ == "__main__":
    if not OPENAI_API_KEY or not PINECONE_API_KEY or not PINECONE_ENVIRONMENT:
        print("Please set OPENAI_API_KEY, PINECONE_API_KEY, and PINECONE_ENVIRONMENT environment variables.")
    else:
        try:
            rag_index = process_pdf_for_rag(PDF_PATH)
            print("RAG setup complete. You can now query your index.")
            # Example of how to query the index (requires a query engine)
            # query_engine = rag_index.as_query_engine()
            # response = query_engine.query("What is the main topic of this document?")
            # print(response)
        except Exception as e:
            print(f"An error occurred: {e}")
            print("Please ensure your API keys are correct and your Pinecone environment/index are properly configured.")