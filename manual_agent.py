import streamlit as st
from langchain_community.llms import Ollama
from langchain.text_splitters import CharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Function to extract text
def extract_text(uploaded_file):
    if uploaded_file.name.endswith('.pdf'):
        from PyPDF2 import PdfReader
        reader = PdfReader(uploaded_file)
        text = ''
        for page in reader.pages:
            text += page.extract_text() or ''
        return text
    else:
        return uploaded_file.read().decode(errors='ignore')

# Main app
st.title("Lab Manual Q&A with Local Ollama LLM")

# Upload a document
uploaded_file = st.file_uploader("Upload lab manual (PDF or TXT)", type=["pdf", "txt"])

# Input question
question = st.text_input("Ask a question about the manual:")

if uploaded_file and question:
    # Extract text
    with st.spinner("Processing document..."):
        document_text = extract_text(uploaded_file)

        # Chunk text for embedding
        splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        docs = splitter.create_documents([document_text])

        # Create embeddings
        embeddings = OllamaEmbeddings(model="llama3")
        vectordb = Chroma.from_documents(docs, embeddings)
        retriever = vectordb.as_retriever()

        # Initialize LLM
        llm = Ollama(model="llama3")
        qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    # Generate answer
    answer = qa_chain.run(question)
    st.write("**Answer:**")
    st.success(answer)
