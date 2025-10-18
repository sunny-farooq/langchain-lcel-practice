from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from fastapi import FastAPI
import uvicorn
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langserve import add_routes

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")


system_template = "translate the following into {language}:"

prompt_template=ChatPromptTemplate.from_messages([
    ('system', system_template),
    ('user','{text}')
])

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",convert_system_message_to_human=True)

parser = StrOutputParser()
chain = prompt_template | model | parser

app = FastAPI(
    title="MY LLM API",
    description="My First LLM API",
    version="1.0"
)



add_routes(
    app,
    chain,
    path="/chain"
    
)
if __name__=="__main__":
    uvicorn.run(app,host="localhost", port=8000)