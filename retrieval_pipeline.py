import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv 
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

base_url = os.getenv("LM_STUDIO_BASE_URL")
api_key = os.getenv("LM_STUDIO_API_KEY")
model = os.getenv("LM_STUDIO_MODEL")   # cannot channge the model that we originaly used to ingest the data
embedding_model = OpenAIEmbeddings(
        base_url=base_url ,  
        api_key= api_key, 
        model = model ,
        # Prevents LangChain from trying to validate OpenAI specific token rules on your local Nomic model
        check_embedding_ctx_length=False
    )

persist_directory = "db/chroma_db"
db = Chroma(
    persist_directory = persist_directory,
    embedding_function=embedding_model,
    collection_metadata = {"hnsw:space" : "cosine"} # which alsorith that the retriever needed to use to match the query
)
print(f"DEBUG: Number of items inside this collection: {db._collection.count()}")

query = "how can i know the tyre's manufacturing date" 

'''
retriever = db.as_retriever(
    search_type="similarity",  # Strips the threshold constraint
    search_kwargs={"k": 5}     # Just gives us the top 5 closest matches
)
'''

retriever = db.as_retriever(
    search_type = "similarity_score_threshold",
    search_kwargs={
        "k":5,  # it is goign to retrive the vecotrs with the top 5 similarity score
        "score_threshold":0.5,  # scores range from 0-1 . if score is 0 it is a very waek/ no match , if it is 1 is it a very strong / perfect match
        }
    ) 

relevant_docs = retriever.invoke(query)

print(f"The user query is {query}")
for i, doc in enumerate(relevant_docs,1) :
    print(f"Document {i} : \n\t{doc.page_content}\n")


context_block = []

for i, doc in enumerate(relevant_docs,1) :
    context_block.append(f"--START OF DOCUMENT {i}--  \n{doc.page_content}\n --EEND OF DOCUMENT--")
documents_context = "\n\n".join(context_block)

combined_input = f"""You are a precise automotive support assistant. Your task is to answer the user's query using ONLY the verified text segments provided below.

### RETRIEVED MANUAl DOCUMENTS
{documents_context}

### USER QUERY
{query}

### INSTRUCTIONS
1. Analyze the retrieved documents above to see if they answer the user's query.
2. Provide a clear, step-by-step summary based strictly on the text.
3. Do not assume, extrapolate, or use outside knowledge. 
4. If the answer is truly missing from the documents above, reply exactly with: "I do not have the relevant information from the retrieved documents."
"""
gemini_model = os.getenv("GEMINI_MODEL")    

model = GoogleGenerativeAI(model = gemini_model,temperature = 0.3)    #initializing the model

messages = [
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content=combined_input)
]

result = model.invoke(messages)

print(f"THE LLM'S RESPONSE\n\n{result}\n{"-"*10}")