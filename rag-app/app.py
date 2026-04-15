import streamlit as st
from PyPDF2 import PdfReader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv(override=True)

# ── Prompt Template ──────────────────────────────────────────
prompt_template = """
Answer the following question based only on the provided context:
<context>
{context}
</context>
<question>
{input}
</question>
"""

# ── LLM ──────────────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# ── Main App ─────────────────────────────────────────────────
def main():
    st.set_page_config(page_title="RAG Chatbot", layout="wide")
    st.subheader("📄 Retrieval Augmented Generation (RAG) Chatbot", divider="blue")

    # ── SIDEBAR: PDF Upload ───────────────────────────────────
    with st.sidebar:
        st.title("Data Loader")
        pdf_docs = st.file_uploader(
            label="Upload your PDFs",
            accept_multiple_files=True
        )

        if st.button("Submit"):
            with st.spinner("Processing PDFs..."):

                # Step 1: Extract text from all PDFs
                content = ""
                for pdf in pdf_docs:
                    reader = PdfReader(pdf)
                    for page in reader.pages:
                        content += page.extract_text()

                # Step 2: Split text into chunks
                splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    chunk_size=512,
                    chunk_overlap=16
                )
                chunks = splitter.split_text(content)
                st.success(f"✅ {len(chunks)} chunks created")

                # Step 3: Create embeddings + store in ChromaDB
                embedding_model = OpenAIEmbeddings()
                vector_store = Chroma.from_texts(
                    chunks,
                    embedding_model,
                    collection_name="data_collection"
                )

                # Step 4: Create retriever and save in session
                retriever = vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                )
                st.session_state.retriever = retriever
                st.success("✅ Vector database ready!")

    # ── MAIN AREA: Chatbot ────────────────────────────────────
    st.subheader("💬 Chatbot")
    user_question = st.text_input("Ask your question:")

    if user_question:
        if "retriever" not in st.session_state:
            st.warning("⚠️ Please upload and submit a PDF first.")
        else:
            with st.spinner("Searching..."):
                # Step 5: Retrieve relevant chunks
                context_docs = st.session_state.retriever.invoke(user_question)
                context_list = [d.page_content for d in context_docs]
                context_text = ". ".join(context_list)

                # Step 6: Build prompt and call LLM
                prompt = prompt_template.format(
                    context=context_text,
                    input=user_question
                )
                resp = llm.invoke(prompt)

                # Step 7: Display response
                st.markdown("###  Answer:")
                st.write(resp.content)

if __name__ == "__main__":
    main()