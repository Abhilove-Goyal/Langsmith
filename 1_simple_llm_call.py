from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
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

# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

# model = ChatOpenAI()
parser = StrOutputParser()

# Chain: prompt → model → parser
chain = prompt | model | parser

# Run it
result = chain.invoke({"question": "What is the capital of India?"})
print(result)
