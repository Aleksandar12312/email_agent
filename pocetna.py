from langchain_google_genai import ChatGoogleGenerativeAI

llm= ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    google_api_key="TVOJ_GEMINI_API_KEY",
    temperature=0.5  
)