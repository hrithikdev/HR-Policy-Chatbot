import os
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

def upload_htmls():
    """
    This function does the following:
    1. Reads recurively through the given folder hr-policies (within current folder)
    2. Loads the Pages (Documents)
    3. Loaded documents are split into chunks using Splitter
    4. These chunks are converted into Language Embeddings and loaded as vectors into a local FAISS Vectors Database
    """

    #Load all the HTML pages in the given folder structure recursively using Directory Loader
    loader = DirectoryLoader(path="hr-policies")
    documents = loader.load()
    print(f"{len(documents)} Pages Loaded")

    #Split loaded documents into Chunks using CharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", " ", ""]
    )

    split_documents = text_splitter.split_documents(documents=documents)
    print(f"Split into {len(split_documents)} Documents...")

    print(split_documents[0].metadata)

    #Upload chunks as vector embeddings into FAISS
    embeddings = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY"))
    db = FAISS.from_documents(split_documents, embeddings)
    #Save the FAISS DB locally
    db.save_local("faiss_index")

def faiss_query():
    """
    This function does the following:
    1. Load the local FAISS Database
    2. Trigger a Semantic Similarity Search using a Query
    3. This retrieves semantically matching Vectors from the DB
    """

    embeddings = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY"))
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    query = "Explain the Candidate Onboarding process."
    docs = new_db.similarity_search(query)

    #Print all the extracted Vectors from the above Query
    for doc in docs:
        print("---- Page ----")
        print(doc.metadata['source'])
        print("---- Content ----")
        print(doc.page_content)

if __name__ == "__main__":
    #The below code 'upload_htmls()' is executed only once and then commeted as the Vector Database is experiments
    #upload_htmls()
    #The below function is experimental to trigger a semantic search on the Vector DB
    faiss_query()