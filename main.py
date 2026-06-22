from fastapi import FastAPI, UploadFile, HTTPException
import fitz
import cohere
import os
from dotenv import load_dotenv
from supabase import create_client
from groq import Groq

load_dotenv()

app = FastAPI(title="RAG API")

# Initialize Cohere client
co = cohere.Client(os.getenv("COHERE_API_KEY"))

# Initialize Supabase client
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))


def get_embedding(text):
    # Send text to Cohere, get back 384 numbers
    response = co.embed(
        texts=[text], model="embed-english-light-v3.0", input_type="search_document"
    )
    return response.embeddings[0]


def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


@app.get("/")
def health_check():
    return {"status": "RAG API is running"}


@app.get("/test-embedding")
def test_embedding():
    sample = "This is a test sentence"
    embedding = get_embedding(sample)
    return {"dimensions": len(embedding), "first_5_values": embedding[:5]}


@app.post("/upload")
async def upload_document(file: UploadFile):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files accepted")
    contents = await file.read()
    pdf = fitz.open(stream=contents, filetype="pdf")
    full_text = ""
    for page in pdf:
        full_text += page.get_text()
    chunks = chunk_text(full_text)
    # For each chunk, get embedding and store in Supabase
    for chunk in chunks:
        embedding = get_embedding(chunk)

        supabase.table("documents").insert(
            {"content": chunk, "embedding": embedding, "filename": file.filename}
        ).execute()

    return {
        "filename": file.filename,
        "chunks_stored": len(chunks),
        "status": "uploaded and stored",
    }

    from groq import Groq


# Initialize Groq client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


@app.post("/ask")
async def ask_question(question: str):
    # Step 1: Convert question to embedding
    question_embedding = get_embedding(question)

    # Step 2: Search Supabase for most similar chunks
    results = supabase.rpc(
        "match_documents", {"query_embedding": question_embedding, "match_count": 3}
    ).execute()

    # Step 3: Build context from retrieved chunks
    context = ""
    for result in results.data:
        context += result["content"] + "\n\n"

    # Step 4: Send context + question to Groq
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": f"Answer the question using only the context below:\n\n{context}",
            },
            {"role": "user", "content": question},
        ],
    )

    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "chunks_used": len(results.data),
    }
