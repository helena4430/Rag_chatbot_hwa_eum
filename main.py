import os
from fastapi import FastAPI
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langserve import add_routes
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List, Any
import uvicorn


from langserve import add_routes

load_dotenv()
loader1 = PyPDFLoader("./data/매칭규칙.pdf")
loader2 = TextLoader("./data/이용약관.txt", encoding = "utf-8")

docs = loader1.load() + loader2.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
split_docs =  text_splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector = FAISS.from_documents(documents=split_docs, embedding = embeddings)
retriever = vector.as_retriever()

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature= 0)

prompt = ChatPromptTemplate.from_template("""
아래의 제공된 문서를 참고하여 질문에 답변해 주세요. 답변만 보여주세요
답변의 끝에는 반드시 참고한 문서의 출처(Source)를 명시해 주세요.

<context>
{context}
</context>

질문: {input}
""")
chain = create_stuff_documents_chain(llm, prompt)


app = FastAPI(
    title="LangChain RAG Chatbot",
    version="1.0",
    description="이용약관 및 매칭규칙을 알려주는 챗봇입니다."
)

class Input(BaseModel):
    input: str = Field(description="질문을 입력하세요")
class Output(BaseModel):
    answer: str = Field(description="챗봇의 답변")
    context: List[Any] = Field(description="참고한 문서의 출처")


final_chain = create_retrieval_chain(retriever, chain).pick("answer")
final_chain = final_chain.with_types(input_type=Input, output_type=Output)

add_routes(
    app,
    final_chain,
    path="/chat",
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)