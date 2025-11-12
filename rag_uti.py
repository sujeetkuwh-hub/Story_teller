import os
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

#load environement variables from .env files
load_dotenv()
#to set working directory
working_dir=os.path.dirname(os.path.abspath(__file__))

#loa the embedding model
embedding=HuggingFaceEmbeddings()

llm=ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.0
)

def process_documents_to_chroma_db(file_name):
    # Load the pdf document using UnstructuredPDFLoader
    loader=UnstructuredPDFLoader(f"{working_dir}/{file_name}")
    documents=loader.load()
    #split the text into chunks for embedding
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    texts=text_splitter.split_documents(documents)
    #store the documents chunks in a Chroma vector database
    vectordb=Chroma.from_documents(
        documents=texts,
        embedding=embedding,
        persist_directory=f"{working_dir}/doc_vectorstore",
    )
    return 0

def answer_question(user_question):
    vectordb=Chroma(
        persist_directory=f"{working_dir}/doc_vectorstore",
        embedding_function=embedding,
    )

    #Create a retrievalQA for document search

    #Create a Retriever for documents search
    retriever=vectordb.as_retriever()

    qa_chain=RetrievalQA.from_chain_type(
        llm=llm,
        chain="stuff",
        retriever=retriever,
    )
    response=qa_chain.invoke({"query":user_question})
    answer=response["result"]
    return answer
