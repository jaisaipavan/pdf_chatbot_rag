#create a working code for rag_vectorless

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq

# Initialize Groq client
client = Groq(api_key="enter your groq api key")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Read PDF
try:
    reader = PdfReader("data/ai-cybersecurity-paper.pdf")
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + " "
except Exception as e:
    print(f"Error reading PDF: {e}")
    exit(1)

# Clean text and split it into words to create better chunks
text = text.replace("\n", " ").strip()
words = text.split()
chunk_size = 150
overlap = 30
chunks = []
for i in range(0, len(words), chunk_size - overlap):
    chunk_text = " ".join(words[i:i + chunk_size])
    if chunk_text.strip():
        chunks.append(chunk_text)

print(f"Created {len(chunks)} chunks.")

# Create embeddings
embeddings = model.encode(chunks).tolist()

# Create vector database
chroma_client = chromadb.Client()
# get_or_create_collection avoids error if run multiple times
collection = chroma_client.get_or_create_collection(name="pdf_knowledge")

# Clear existing data if we want to refresh
if collection.count() > 0:
    collection.delete(ids=[str(i) for i in range(collection.count())])

# Store chunks in vector DB in a batch for faster processing
if chunks:
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[str(i) for i in range(len(chunks))]
    )

print("PDF processed successfully!")

# Chat loop
while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context = " ".join(results["documents"][0])

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Answer using the provided context."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
        ]
    )

    print("\nAnswer:")
    print(response.choices[0].message.content)

    #create a function to save the conversation to a file
    def save_conversation(conversation):
        with open("conversation.txt", "a") as file:
            file.write(conversation)
    save_conversation(f"Question: {question}\nAnswer: {response.choices[0].message.content}\n")
    print("Conversation saved to file")