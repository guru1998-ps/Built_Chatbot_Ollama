import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LangSmith tracking (optional)
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACKING_V2"] = "True"
os.environ["LANGCHAIN_PROJECT"] = "Q&A ChatBoat with Openai"

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond to the user queries."),
    ("user", "Question: {question}")
])

# Function to generate response
def generated_response(user_input, api_key, model_name, temperature, max_tokens):
    llm = ChatGoogleGenerativeAI(
        google_api_key=api_key,
        model=model_name,
        temperature=temperature,
        max_output_tokens=max_tokens
    )
    
    # Format prompt with input
    messages = prompt.format_messages(question=user_input)
    
    # Get response
    response = llm.invoke(messages)
    
    # Return just the text content
    return response.content if hasattr(response, "content") else str(response)

# Streamlit app UI
st.title("Q&A Chatbot with OpenAI or Gemini")
st.sidebar.title("Settings")

api_key = st.sidebar.text_input("Enter your API key", type="password")
model_name = st.sidebar.selectbox("Select the model", ["gemini-1.5-pro","gemini-2.5-pro-preview-05-06","gemini-1.5-flash"])
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=1, max_value=1024, value=100)

st.write("Please ask your question:")
user_input = st.text_input("Enter your prompt")
# add api key
if user_input and api_key:
    try:
        response = generated_response(user_input, api_key, model_name, temperature, max_tokens)
        st.write("### Answer:")
        st.write(response)
    except Exception as e:
        st.error(f"Error: {str(e)}")