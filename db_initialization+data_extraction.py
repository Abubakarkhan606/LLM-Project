import os
import re
import json
import uuid
from pathlib import Path
from pdf2image import convert_from_path
import pytesseract
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


DATA_DIR = "data"  # base folder containing subject folders
OUTPUT_DIR = "processed_data"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_text_from_pdf(pdf_path):
    """
    Extract text from PDF.
    If text-based, use PyPDF2.
    If image-based, use OCR (pytesseract).
    """
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        if len(text.strip()) > 100:
            return text
        else:
            # OCR fallback
            print(f"OCR fallback for {pdf_path}")
            return ocr_pdf(pdf_path)
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ocr_pdf(pdf_path)


def ocr_pdf(pdf_path):
    pages = convert_from_path(pdf_path)
    text = ""
    for page in pages:
        text += pytesseract.image_to_string(page, lang="eng")
    return text

def clean_text(text):
    text = re.sub(r'Page \d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9.,:;!?()\-–+=/%\s]', '', text)
    return text.strip()

def concept_chunker(text, subject, book_name):
    """
    Split text by sections/chapters or heuristic paragraph-based chunks.
    """
    # Split by potential headings (common in textbooks)
    pattern = r"(?:Chapter|Section|Topic|Unit)\s*\d*[:\-]?\s*"
    parts = re.split(pattern, text)
    chunks = []

    for part in parts:
        if len(part.strip()) < 150:
            continue

        # Try to extract concept title (first sentence or first line)
        first_line = part.strip().split(".")[0][:80]
        concept = re.sub(r'[^a-zA-Z0-9 ]', '', first_line).strip() or "General Concept"
        anchor = f"{book_name.lower()}–{concept.lower().replace(' ', '-')}"
        chunk = {
            "id": str(uuid.uuid4()),
            "subject": subject,
            "book": book_name,
            "concept": concept,
            "anchor": anchor,
            "content": part.strip()
        }
        chunks.append(chunk)

    return chunks

def process_all_pdfs():
    all_chunks = []

    for subject in os.listdir(DATA_DIR):
        subject_path = os.path.join(DATA_DIR, subject)
        if not os.path.isdir(subject_path):
            continue

        print(f"\nProcessing subject: {subject}")

        for pdf_file in os.listdir(subject_path):
            if not pdf_file.lower().endswith(".pdf"):
                continue

            pdf_path = os.path.join(subject_path, pdf_file)
            book_name = Path(pdf_file).stem
            print(f"   → Extracting {pdf_file} ...")

            raw_text = extract_text_from_pdf(pdf_path)
            cleaned_text = clean_text(raw_text)
            chunks = concept_chunker(cleaned_text, subject, book_name)
            all_chunks.extend(chunks)
            print(f"{len(chunks)} chunks extracted.")

    # Save all chunks as JSON
    output_json = os.path.join(OUTPUT_DIR, "corpus.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\nCorpus saved at: {output_json}")
    print(f"   Total chunks: {len(all_chunks)}")
    return all_chunks

def build_vector_db(chunks):
    print("\nBuilding ChromaDB index...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.Client()
    collection = client.create_collection("fsc_corpus")

    for i, doc in enumerate(chunks):
        embedding = model.encode(doc["content"])
        collection.add(
            ids=[doc["id"]],
            documents=[doc["content"]],
            metadatas=[{
                "subject": doc["subject"],
                "book": doc["book"],
                "concept": doc["concept"],
                "anchor": doc["anchor"]
            }],
            embeddings=[embedding]
        )
        if (i + 1) % 100 == 0:
            print(f"   → Indexed {i+1} chunks")

    print("\nVector index built successfully! Ready for RAG queries.")
    return collection

if __name__ == "__main__":
    chunks = process_all_pdfs()
    build_vector_db(chunks)
