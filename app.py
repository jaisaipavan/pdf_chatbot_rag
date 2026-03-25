import streamlit as st
import os

# Load all documents
def load_docs():
    docs = []
    for file in os.listdir("data"):
        if file.endswith(".txt"):
            with open(os.path.join("data", file), "r", encoding="utf-8") as f:
                docs.append(f.read())
    return docs

documents = load_docs()

# Simple keyword search
def retrieve(query):
    results = []
    for doc in documents:
        if query.lower() in doc.lower():
            results.append(doc)
    return results

st.title("Vectorless RAG")

query = st.text_input("Ask something:")

if query:
    results = retrieve(query)

    if results:
        context = "\n".join(results)

        st.subheader("Retrieved Context:")
        st.write(context)

        # Fake "LLM response" (simple version)
        st.subheader("Answer:")
        st.write(context)

    else:
        st.write("No relevant results found.")