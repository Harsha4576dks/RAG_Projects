from pypdf import PdfReader
from dotenv import load_dotenv
from openai import OpenAI
import os


load_dotenv()

openai_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)
def extract_text(pdf_path):

    reader = PdfReader(pdf_path)
    pages = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        pages.append({
            "page_number": page_number + 1,
            "text": text
        })

    return pages

def create_chunks(pages):

    chunks = []

    chunk_size = 500
    overlap = 100

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page_number": page["page_number"]
                })

            start += chunk_size - overlap

    return chunks


def generate_embeddings(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    response = openai_client.embeddings.create(
        model="nvidia/nemotron-3.5-embed-1b:free",
        input=texts
    )

    embeddings = [
        item.embedding
        for item in sorted(
            response.data,
            key=lamda item: item.index
        )
    ]

    return embeddings