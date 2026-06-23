import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

persist_directory = os.getenv("DB_LOC")

base_url = os.getenv("LM_STUDIO_BASE_URL")
api_key = os.getenv("LM_STUDIO_API_KEY")
model = os.getenv("LM_STUDIO_MODEL")   # cannot channge the model that we originaly used to ingest the data
# this model (named as embeddings) is used to embed the seach question into a vector for comparison 
embeddings = OpenAIEmbeddings(
        base_url=base_url ,  
        api_key= api_key, 
        model = model ,
        # Prevents LangChain from trying to validate OpenAI specific token rules on your local Nomic model
        check_embedding_ctx_length=False
    )

# connect to document database
db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings 
)

gemini_model = os.getenv("GEMINI_MODEL")    
# this model acts as the llm that is taking in the seach question and giving the response
model = ChatGoogleGenerativeAI(
    model = gemini_model,
    temperature = 0.3
)

chat_history = []

def ask_question(user_question) :
    print(f"You asked {user_question}")

    # Step 1 : Make the question better using conversational history\
    if chat_history :
        messages = (
            [SystemMessage(content =  "given the chat history , reqrite the question to be standalone and searchable. Just return the rewitten question")]
            +
            chat_history
            +
            [HumanMessage(content = user_question)]
        )

        # because initially we dont need to anotate the user question based on the chat history , so we only invoke the model in the if block not outside it 
        result  = model.invoke(messages)
        search_question = result.content
        print(f"Searching for : {search_question}")

    else :
        search_question = user_question

    retriever = db.as_retriever(
        search_type = "similarity_score_threshold",
        search_kwargs= {
            "k" :5 ,
            "score_threshold" : 0.5 
        }
    )
    '''how can i find the manufacturing date of tyres'''
    relevant_docs = retriever.invoke(search_question)   # now we have retrieved the relevant documents regarding the new search question
    # combining all the new/ retrieved documenets into a context block 
    context_block = []
    for i, doc in enumerate(relevant_docs,1) :
        context_block.append(f"--START OF DOCUMENT {i}--  \n{doc.page_content}\n --EEND OF DOCUMENT--")
    documents_context = "\n\n".join(context_block)

    # creating a new query
    combined_input = f"""You are a precise automotive support assistant. Your task is to answer the user's query using ONLY the verified text segments provided below.

    ### RETRIEVED MANUAl DOCUMENTS
    {documents_context}

    ### USER QUERY
    {search_question}

    ### INSTRUCTIONS
    1. Analyze the retrieved documents above to see if they answer the user's query.
    2. Provide a clear, step-by-step summary based strictly on the text.
    3. Do not assume, extrapolate, or use outside knowledge. 
    4. If the answer is truly missing from the documents above, reply exactly with: "I do not have the relevant information from the retrieved documents."
    """

    generation_messages = (
        [SystemMessage(content="You are a helpful assistant.")]
        +
        chat_history
        +
        [HumanMessage(content=combined_input)]
    )

    answer = model.invoke(generation_messages)

    # Step 5 : to remeber this conversation, append the user's question and the answer provided by the llm into chat_history block
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content = answer.content))

    print(f"Answer : {answer.content}\n{"-"*10}")


def start_chat() :
    print("Ask me a question about the kia user manual .\nType 'quit' if you want to exit the chat mode")

    while True :
        query = input("Ask me a question : ")
        query = query.lower()
        if query == "quit" :
            print("Godbye")
            break
        ask_question(query)

if __name__ == "__main__" :
    start_chat()