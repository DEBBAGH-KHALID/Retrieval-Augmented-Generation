import os

import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


load_dotenv()  # lit GOOGLE_API_KEY dans le fichier .env


def extract_text(pdf_docs):
    """Extraire le texte de tous les PDF."""
    pdf_content = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            pdf_content += (page.extract_text() or "") + "\n"
    return pdf_content


def split_text(pdf_content):
    """Découper en chunks de 1000 caractères avec un chevauchement de 200."""
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_text(pdf_content)


def build_rag_chain(chunks):
    """Créer le vector store FAISS et la chaîne RAG."""
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vector_store = FAISS.from_texts(texts=chunks, embedding=embeddings)

    prompt = ChatPromptTemplate.from_template(
        "Réponds à la question uniquement selon le contexte. "
        "Si la réponse n'y est pas, dis que tu ne sais pas.\n\n"
        "Contexte :\n{context}\n\nQuestion : {input}"
    )
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
    combine_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    return create_retrieval_chain(retriever, combine_chain)


def main():
    st.set_page_config(layout="wide")
    st.subheader("Retrieval Augmented Generation")

    with st.sidebar:
        st.title("Data Loader")
        if os.path.exists("rag.png"):
            st.image("rag.png", width=500)
        pdf_docs = st.file_uploader(
            label="Upload Your PDFs",
            type="pdf",
            accept_multiple_files=True,
        )
        if st.button("Submit"):
            if not pdf_docs:
                st.warning("Ajoutez au moins un PDF.")
            else:
                with st.spinner("Loading..."):
                    chunks = split_text(extract_text(pdf_docs))
                    if not chunks:
                        st.error("Aucun texte trouvé (PDF scanné ?).")
                    else:
                        st.session_state.rag_chain = build_rag_chain(chunks)
                        st.success(f"{len(chunks)} chunks indexés.")

    st.subheader("Chatbot zone")
    user_question = st.text_input("Question :")
    if user_question:
        if "rag_chain" not in st.session_state:
            st.info("Chargez d'abord vos PDF puis cliquez sur Submit.")
        else:
            with st.spinner("Réflexion..."):
                result = st.session_state.rag_chain.invoke({"input": user_question})
            st.write(result["answer"])


if __name__ == "__main__":
    main()