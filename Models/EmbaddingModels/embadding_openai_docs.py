from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

embadding=OpenAIEmbeddings(model="text-embedding-3-small",dimensions=32)

document=[
    "write about hikyuu anime","write about one piece anime",
          "write about naruto anime",
          "write about dragon ball anime"
]

result=embadding.embed_documents(document)
print(str(result))