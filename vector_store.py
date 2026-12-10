
import chromadb
from embeddings import create_embedding
from pypdf import PdfReader
import re

# Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="document_collection"
)

# PDF file path
pdf_path = "documents/AI&ML PS3.pdf"
source_name = "AI&ML PS3.pdf"

# Remove old chunks of this PDF
collection.delete(
    where={"source": source_name}
)

# Read PDF
reader = PdfReader(pdf_path)

chunks = []
page_numbers = []

chunk_size = 1000
overlap = 150

# Extract text page by page
for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text()

    if not text:
        continue

    text = re.sub(r"\s+", " ", text).strip()

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Avoid splitting words
        if end < len(text):
            split_position = text.rfind(" ", start, end)

            if split_position > start:
                end = split_position

        chunk = text[start:end].strip()

        # Ignore tiny chunks
        if len(chunk) >= 50:
            chunks.append(chunk)
            page_numbers.append(page_number)

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)

# Store chunks in ChromaDB
for index, chunk in enumerate(chunks):

    embedding = create_embedding(chunk)

    collection.add(
        ids=[f"original_pdf_{index}"],
        documents=[chunk],
        embeddings=[embedding],
        metadatas=[{
            "source": source_name,
            "page": page_numbers[index]
        }]
    )

print("Total Chunks Stored:", len(chunks))
print("Old Duplicate Chunks Removed!")
print("Documents Stored Successfully!")
