# where we are going to lean all of the source documemnts, chunk it, embed it and  
import os
from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # this class is to chunk the text
from langchain_openai import OpenAIEmbeddings   # this class is to embed all of the chunks created
from langchain_chroma import Chroma # vector db - chroma allows us to load it locally
from dotenv import load_dotenv 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import time 

load_dotenv()

def load_documents(docs_path = "docs") :
    "loading all files from the docs directory "
    print(f"loading all the contents from {docs_path} directory ....")

    # checking if the path exists
    if not os.path.exists(docs_path) :
        raise FileNotFoundError(f"The directory {docs_path} does not exist")
    
    loader = DirectoryLoader(
        path =  docs_path,
        glob = "*.pdf", # this tells the loader to check for only pdf files and ignore all of the rest of the documents
        loader_cls = PyMuPDFLoader,
        use_multithreading=True
    )

    documents = loader.load() # this is going to give you a list of Langchain Document objects

    if len(documents) == 0 :
        raise FileExistsError(f"No pdf file was found in the path{docs_path}")
    
    '''
    for i,doc in enumerate(documents[:2]) :
        print(f"\nDocument{i+1}")
        print(f"    Source: {doc.metadata['source']}")
        print(f"    Content Length : {len(doc.page_content)} characters")
        print(f"    Content Preview : {doc.page_content[:100]}")
        print(f"    Metadata : {doc.metadata}")
    '''
    return documents
    


def chunk_documents(documents, chunk_size = 800, chunk_overlap = 100) :
    # Recommendation: Set an overlap (e.g., 100) so context isn't lost at text boundaries
    '''this function splits the document into smaller chunks with overlap '''
    print("chunking documents....")

    text_splitter = RecursiveCharacterTextSplitter(  # initializing the method
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)

    '''
    if chunks :
        for i, chunk in enumerate(chunks[:5]) :
            print(f"Chunk no {i}")
            print(f"    Source : {chunk.metadata["source"]}")
            print(f"    Length : {len(chunk.page_content)}")
            print(f"    Content : ")
            print(chunk.page_content)
            print("_"*50)
    else :
        raise Exception("The chunking was not performed properly")

    if len(chunks) > 5 :
        print(f"\n...... and {len(chunks)-5} more chunks")
    '''
    return chunks
    
import time # ◄--- FIX 0: Don't forget to import time!

def store_vectors(chunks, persist_directory="db/chroma_db") :
    """This function creates a chroma db and handles API rate limits."""
    print("Initializing Local LM Studio Embeddings Model....")

    # getting the environment keys
    base_url = os.getenv("LM_STUDIO_BASE_URL")
    api_key = os.getenv("LM_STUDIO_API_KEY")
    model = os.getenv("LM_STUDIO_MODEL")

    embedding_model = OpenAIEmbeddings(
        base_url=base_url ,  
        api_key= api_key, 
        model = model ,
        # Prevents LangChain from trying to validate OpenAI specific token rules on your local Nomic model
        check_embedding_ctx_length=False
    )

    vector_store = Chroma.from_documents(
        documents = chunks ,
        embedding=embedding_model, 
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}   
    )

    print("\nFinished creating the vector store....")
    return vector_store

def verify(vector_store) :
    # checking if the database has been populated
    db_data = vector_store.get()
    total_chunks = len(db_data['ids']) #  counting how many items are inside of the 'ids'array
    print(f"The vector database contains {total_chunks} embedded chunks")

    # to check if the data isnt corrupted or anything during storing , inspecting a sampel document
    if total_chunks > 0 :
        print(f"\n--sample document--")
        print(f"    First chunk id : {db_data['ids'][0]}")
        print(f"First Chunk Content : {db_data['documents'][0][:150]}")# Shows first 150 chars
    else :
        raise Exception("the database is empty")
    

def main() : 
    print("main fn")

    '''
    inside of this main fn we write sub funtions that perform 
        1. loading of the files
        2. chunking of the files
        3. embeding and store it in in the vector database
    '''

    # loading all of the dicuments
    documents = load_documents(docs_path = "docs")

    # chunking of the loaded documents
    chunks = chunk_documents(documents)

    # embedding of the chunks created and storing them inside of a vector database
    vector_store = store_vectors(chunks) 

    verify(vector_store)
    


if __name__ == "__main__" :
    main()