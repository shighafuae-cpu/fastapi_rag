import os
from fastapi import FastAPI
from typing import Optional
from pydantic import BaseModel
from libs.rag import (
    #Chatbot_qa_rag_pdf,
    embed_docs,
    load_vector_store,
    generate_answer_rag
)
from libs.agent import (
    generate_answer_agent_tools
)


app = FastAPI()
rag_pdf_dir = os.path.join("docs", "rag_pdfs")
rag_pdf_index_dir = os.path.join("docs", "output_rag_pdfs")

@app.get("/")
def read_root():
    return {"Message": "This is my F***cking portfolio, I created from scratch"}

@app.get("/embed_rag_pdf")
def embed_rag_pdf():
    result = embed_docs(rag_pdf_dir, rag_pdf_index_dir);
    return {"response": result};


# -----------------------------
# Request Model
# -----------------------------
class QueryRequest(BaseModel):
    question: str

@app.post("/rag_question")
def rag_question(request: QueryRequest):
    index_path = os.path.join("docs","output_rag_pdfs", "vectors.index")
    docs_path = os.path.join("docs","output_rag_pdfs", "metadata.pkl")

    if not os.path.exists(index_path) or not os.path.exists(docs_path):
        raise HTTPException(status_code=404, detail="Tag data not found")
    
    index, documents = load_vector_store(index_path, docs_path)
    # context = retrieve_context(request.question, index, documents)
    answer = generate_answer_rag(request.question, index, documents)

    return {"answer" : answer}

@app.post("/agent_tool_question")
def agent_tool_question(request: QueryRequest):
    answer = generate_answer_agent_tools(request.question)
    return {"answer": answer}