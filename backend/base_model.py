import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()



base_model = ChatGroq(
    model= "openai/gpt-oss-120b",
    temperature= 0.2,
    api_key= os.getenv("GROQ_API_KEY")
)




if __name__ == "__main__":
    response = base_model.invoke("What is the capital of India?")
    print(response.content)