from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embadding=OpenAIEmbeddings(model="text-embedding-3-small",dimensions=300)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query='Who is virat kohli?'

doc_embaddings=embadding.embed_documents(documents)
query_embadding=embadding.embed_query(query)

score=cosine_similarity([query_embadding], doc_embaddings)[0]

index,score=sorted(enumerate(score),key=lambda x:x[1])[-1]

print(query)
print(documents[index])
print("Similarity Score:",score)