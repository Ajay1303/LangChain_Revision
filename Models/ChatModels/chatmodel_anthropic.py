from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model=ChatAnthropic()

result=model.invoke("who is monkey d. luffy in one piece anime")
print(result.content)