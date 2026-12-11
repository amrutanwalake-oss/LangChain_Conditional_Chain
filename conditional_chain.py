from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal

load_dotenv()

parser = StrOutputParser()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.9
) 

class feddback(BaseModel):
    sentiment:Literal['positive','negative'] = Field(description="Give the sentiment of the feedback")

parser2 = PydanticOutputParser(pydantic_object=feddback)

prompt1 = PromptTemplate(
    template ="Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}",
    input_variables = ["feedback"],
    partial_variables= {'format_instruction':parser2.get_format_instructions()}
)

classfier_chain = prompt1|model|parser2

# result = classfier_chain.invoke({'feedback':'this good product'})

# print(result.sentiment)


prompt2 = PromptTemplate(
    template = "write an appropriate response to this positive feedback {feedback}",
    input_variables= ['feedback']
)

prompt3 = PromptTemplate(
    template = "write an appropriate response to this negative feedback {feedback}",
    input_variables= ['feedback']
)

#condition,chain 
branch_chain =RunnableBranch(
    (lambda x:x['sentiment'].sentiment == 'positive', prompt2|model|parser),
    (lambda x:x['sentiment'].sentiment == 'negative', prompt3|model|parser),
    RunnableLambda(lambda x: "could not find dentiment")
)

chain = classfier_chain| branch_chain

print(chain.invoke({'feedback': 'this is good product '}))
