from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
prompt1 = PromptTemplate(
    template ="Genrate detailed report on {topic}",
    input_variables = ["topic"]
)

prompt2 = PromptTemplate(
    template ="Genrate 5 pointer summary from the following {text}",
    input_variables = ["text"]
)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.9
) 

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

chain_result = chain.invoke({"topic": "Unemployment in India"})

print(chain_result)