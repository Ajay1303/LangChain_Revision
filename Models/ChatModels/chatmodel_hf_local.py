from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs={
       'temprature': 0.5,
       'max_new_tokens': 100
    }
)
model = ChatHuggingFace(llm=llm)

result=model.invoke("write a 4 line poem on one piece anime")
print(result.content)