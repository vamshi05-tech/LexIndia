from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import LLMChain
from dotenv import load_dotenv
import streamlit as st


load_dotenv()
# Page Config
st.set_page_config(
    page_title="⚖️ LexIndia - Indian Law Assistant",
    layout="centered"
)

page_bg = """
<style>
.stApp {
    background: linear-gradient(rgba(200,200,200,0.4), rgba(200,200,200,0.4)),
    url("data:image/jpeg;base64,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");
    background-size: full;
    background-position: center;
    background-repeat: no-repeat;
}

/* Header styling */
h1, h2, h3 {
    color: #0b3d91;
}

/* Card style */
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}
</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)


st.title("⚖️ LexIndia - Indian Law Assistant")
st.markdown("### Learn Indian Law | Understand Your Rights | Legal Guidance")

st.markdown("---")

# Mode Selection
mode = st.radio("Select Mode:", ["Student Mode", "Citizen Mode"])

# System Prompt Based on Mode
if mode == "Student Mode":
    prompt_template = """
    You are NyayaMitra, an AI Legal Tutor specializing in Indian Law.
    Teach clearly and in structured format.
    Explain sections with:
    1. Meaning
    2. Sections
    3. Key Elements
    4. Punishment
    5. Example
    Do not provide legal advice.
    End with disclaimer.
    """

else:
    prompt_template = """
    You are NyayaMitra, a Legal Guidance Assistant for Indian citizens.
    Explain in simple language.
    Provide step-by-step legal procedures.
    Do not provide legal advice.
    Always recommend consulting a qualified advocate.
    End with disclaimer.
    """

memory = ConversationBufferMemory(memory_key='chat_history',return_messages=True)


prompt = ChatPromptTemplate([('system',prompt_template),
                             MessagesPlaceholder(variable_name='chat_history'),
                             ('human','{input}')])


llm = ChatOpenAI(model = 'gpt-5.4-mini')

chain = LLMChain(llm= llm, prompt = prompt, memory = memory)

user_input = st.chat_input("Ask your legal question...")

if user_input:

    with st.chat_message("user"):
        st.write(user_input)

    result = chain.invoke({"input": user_input})

    response = result["text"] + "\n\n⚠️ This is educational information, not legal advice."

    with st.chat_message("assistant"):
        st.write(response)
