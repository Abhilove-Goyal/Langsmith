from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from settings import Settings

load_dotenv()

if Settings.use_local_model:
    # Using local Ollama model
    model = ChatOpenAI(
        model=Settings.llm_model,
        api_key="ollama",  # dummy key for local models
        base_url="http://localhost:11434/v1",
         temperature=0,
        max_tokens=256,
    )
else:
    # Using OpenRouter (if you have credits)
    model = ChatOpenAI(
        model=Settings.llm_model,
        api_key=Settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        max_tokens=256,
    )


prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

# model = ChatOpenAI()

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic': 'Unemployment in India'})

print(result)
