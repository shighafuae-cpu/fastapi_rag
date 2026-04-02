# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_openai import OpenAIEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_classic.chains import create_retrieval_chain
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
# from langchain_core.prompts import ChatPromptTemplate
# #from langchain_chroma import Chroma
# from langchain_community.vectorstores import FAISS
# from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
# from langchain_groq import ChatGroq

import os
import pickle
import faiss
import ollama
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter


from dotenv import load_dotenv
load_dotenv()
## load the GROQ API Key
os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN")
embedding_model = os.getenv("EMBEDDING_MODEL")
ollama_model = os.getenv("OLLAMA_MODEL")

embedder = SentenceTransformer(embedding_model)

def embed_docs(pdf_dir, output_dir):
    all_docs = []

    ## Load docs
    for filename in os.listdir(pdf_dir):
        if filename.lower().endswith('.pdf'):
            pdf_path = os.path.join(pdf_dir, filename)
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            all_docs.append(docs)
    
    ## Split documents into chunks 
    splitter = CharacterTextSplitter(chunk_size = 1000, chunk_overlap=200)
    split_docs = splitter.split_documents(docs)

    ## Create FAISS Vector index
    texts = [doc.page_content for doc in split_docs]
    embeddings = embedder.encode(texts, show_progress_bar=True)
   
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))

    #output_folder = os.path.join(output_dir, f"{subfolder}_index")
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "vectors.index")
    pkl_path = os.path.join(output_dir, "metadata.pkl")
    faiss.write_index(index, index_path)
    with open(pkl_path, "wb") as f:
        pickle.dump(texts, f)
    return f"Index saved to {output_dir}"

def load_vector_store(index_path, docs_path):
    index = faiss.read_index(index_path)
    with open(docs_path, "rb") as f:
        documents = pickle.load(f)
    return index, documents

# def retrieve_context(query, index, documents, k=3):
#     query_embedding = embedding_model.encode([query])
#     distances, indices = index.search(query_embedding.astype(np.float32), k)
#     return [documents[i] for i in indices[0]]

def generate_answer_rag(query, index, documents):
    query_embedding = embedder.encode([query])
    distances, indices = index.search(query_embedding.astype(np.float32), 3)
    context =  [documents[i] for i in indices[0]]

    formatted_context = "\n".join(context)
    prompt = f"""
        You are an expert software company assistant.
        Answer ONLY from the given context.

        Context:
        {formatted_context}

        Question: {query}
    """

    response = ollama.generate(
        model="deepseek-r1:1.5b",
        prompt=prompt,
        options={"temperature": 0.3, "max_tokens": 2000}
    )

    return response

# from dotenv import load_dotenv
# load_dotenv()
# ## load the GROQ API Key
# os.environ['OPENAI_API_KEY']=os.getenv("OPENAI_API_KEY")

# os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN")
# os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")

# groq_api_key=os.getenv("GROQ_API_KEY")

# llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.3-70b-versatile")

# system_prompt = (
#     "You are an assistant for question-answering tasks. "
#     "Use the following pieces of retrieved context to answer "
#     "the question. If you don't know the answer, say that you "
#     "don't know. Use three sentences maximum and keep the "
#     "answer concise."
#     "\n\n"
#     "{context}"
# )

# prompt = ChatPromptTemplate.from_messages(
#     [
#         ("system", system_prompt),
#         ("user", "{input}")
#     ]
# )

# def Chatbot_qa_rag_pdf():
#     embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     #embeddings=OpenAIEmbeddings()


#     ## Read pdf File
#     loader = PyPDFLoader("libs\history_of_jews.pdf")
#     docs = loader.load()
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size= 1000, chunk_overlap = 200)
#     splits = text_splitter.split_documents(docs)
#     #vectore_store = Chroma.from_documents(splits, embeddings)
#     vectors = FAISS.from_documents(splits, embeddings)
#     retriever = vectors.as_retriever()
#     question_answer_chain = create_stuff_documents_chain(llm, prompt)
#     rag_chain = create_retrieval_chain(retriever, question_answer_chain)
#     response=rag_chain.invoke({'input':"give me a summary of the book"})
#     #response=llm.invoke("how are u")
#     return response
