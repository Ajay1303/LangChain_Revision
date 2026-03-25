from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

embadding=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
document=[
    "write about hikyuu anime","write about one piece anime",
          "write about naruto anime",
          "write about dragon ball anime"
]

vector=embadding.embed_documents(document)
print(vector)