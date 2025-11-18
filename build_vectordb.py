import os
import uuid
import json
import re
import time
from itertools import cycle
import dotenv
import chromadb
from chromadb.config import Settings
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted


# ==========================
# Load environment variables
# ==========================
dotenv.load_dotenv()
API_KEYS = [key.strip() for key in os.getenv("GOOGLE_API_KEYS", "").split(",")]
if not API_KEYS:
    raise ValueError("No API keys found in .env")
api_key_cycle = cycle(API_KEYS)

# ==========================
# Configuration
# ==========================
DATA_DIR = "images"
OUTPUT_JSON = "final_data_chunks.json"
VECTOR_DB_DIR = "MCQ_RAG_Chroma_db"
MODEL_NAME = "gemini-2.5-flash"  # Adjust as needed
MAX_RETRIES = 10

# ==========================
# Helper functions
# ==========================
def preprocess_text(text: str) -> str:
    """Clean text from unwanted characters."""
    text = text.replace("\n", " ").replace("\t", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text

PROMPT_COPY= """
You are an OCR text extractor for academic textbooks who knows how to identify headings and chunk text accordingly.

  Your task:
  Extract text from ALL provided images and chunk them using headings..

  ===============================
  RULES FOR IDENTIFYING HEADINGS
  ===============================
  A line MUST be considered a heading ONLY IF:
  1. It uses a different color or shade than the body text.
  2. It has a noticeably larger font size compared to normal text.
  3. It appears alone on its own line (no other text on the same line).
  4. It may or may not start with numbers. Do NOT rely on numbering.
  5. "Solution" is not a seperate header it should be part of the previous heading.
  6. The title at the complete top(header) or complete bottom(footer) of the page should NOT be considered as heading.
  7. The text with unit or Chapter before them should NOT be considered as heading.
  8. If there is no heading for a chunk of text, label the heading of that chunk as "UNSPECIFIED HEADING".

  ===============================
  CHUNKING RULES
  ===============================
  - Each chunk must contain EXACTLY one heading.
  - All text after a heading belongs to that heading until the next heading appears.
  - When a new heading appears, start a new chunk.
  - Remove page numbers, footers, and watermarks.
  - Maintain paragraph structure and line breaks.
  - Remove any text that is not part of the book content (e.g., overlays, annotations).
  - Remove extra characters or artifacts like line breaks(\\n or \n), tabs(\\t or \t), multiple spaces, etc.

  ===============================
  OUTPUT FORMAT (STRICT JSON)
  ===============================
  - The output must be a JSON array of objects.
  - Each object must have two fields: "heading" and "content".
  - The JSON array must not be surrounded by ```JSON or any other text.
  - There must be no explanations, no notes and no markdowns.
  
  The output format example:

  [
      {
          "heading": "<heading text>",
          "content": "<text belonging to this heading>"
      },
      {
          "heading": "<next heading>",
          "content": "<text belonging to next heading>"
      }
  ]

  Do NOT include any extra fields or explanations.
"""

FALLBACK_PROMPT = """
  You must NOT copy copyrighted text verbatim.

  Rewrite or summarize all text while keeping:
    - Meaning intact
    - Headings unchanged
    - Math expressions unchanged
    - The same chunking structure (one heading per chunk)

  CHUNKING RULES:
    - All text after a heading belongs to that heading until the next heading appears.
    - When a new heading appears, start a new chunk.
    - Remove page numbers, footers, and watermarks.
    - Maintain paragraph structure and line breaks.
    - Remove any text that is not part of the book content (e.g., overlays, annotations).
    - Remove extra characters or artifacts like line breaks(\\n or \n), tabs(\\t or \t), multiple spaces, etc.

  OUTPUT:
    Return ONLY a JSON array:
    [
      {
          "heading": "<heading text>",
          "content": "<text belonging to this heading>"
      },
      {
          "heading": "<next heading>",
          "content": "<text belonging to next heading>"
      }
  ]
  """

def call_gemini(image_path: str) -> list:
    """
    Calls Gemini API using GenerativeModel + upload_file approach.
    Returns a list of chunks: [{'heading':..., 'content':...}, ...]
    Handles quota errors, JSON errors, and copyright blocks.
    """
    retries = 0
    while retries < MAX_RETRIES:
        current_key = next(api_key_cycle)
        genai.configure(api_key=current_key)
        try:
            # Initialize the model and upload image
            model = genai.GenerativeModel(MODEL_NAME)
            img = genai.upload_file(image_path)

            # Primary prompt
            response = model.generate_content(
                [PROMPT_COPY, img],
                request_options={"timeout": 500}
            )
            raw = response.text.strip()
            raw_text = raw.replace("```json", "").replace("```", "").strip()

            # Parse JSON
            chunks = json.loads(raw_text)
            processed_chunks = [
                {"heading": preprocess_text(c.get("heading", "")),
                 "content": preprocess_text(c.get("content", ""))}
                for c in chunks
            ]
            return processed_chunks

        except ResourceExhausted:
            # Quota exceeded → switch key and retry
            print(f"Quota exceeded for current key, switching key...")
            retries += 1
            time.sleep(2)
            continue

        except json.JSONDecodeError:
            # Could not parse JSON → retry
            print(f"JSON parse error, skipping {image_path}")
            continue

        except Exception as e:
            # Handle copyright or other model errors
            err_msg = str(e).lower()
            if "copyright_block" in err_msg or "output 4" in err_msg:
                print(f"Copyright issue detected, using fallback summarization for {image_path}...")
                try:
                    response = model.generate_content(
                        [FALLBACK_PROMPT, img],
                        request_options={"timeout": 240}
                    )
                    raw = response.text.strip()
                    chunks = json.loads(raw)
                    processed_chunks = [
                        {"heading": preprocess_text(c.get("heading", "")),
                         "content": preprocess_text(c.get("content", ""))}
                        for c in chunks
                    ]
                    return processed_chunks
                except Exception as fallback_error:
                    print(f"Fallback failed: {fallback_error}, retrying...")
                    retries += 1
                    time.sleep(2)
                    continue
            else:
                print(f"Other error calling Gemini: {e}, retrying...")
                retries += 1
                time.sleep(2)

    print(f"Failed to process {image_path} after {MAX_RETRIES} retries.")
    return []


# ==========================
# Main processing
# ==========================
all_data = []

for subject in os.listdir(DATA_DIR):
    subject_path = os.path.join(DATA_DIR, subject)
    if not os.path.isdir(subject_path):
        continue

    for book in os.listdir(subject_path):
        book_path = os.path.join(subject_path, book)
        if not os.path.isdir(book_path):
            continue

        for chapter in os.listdir(book_path):
            chapter_path = os.path.join(book_path, chapter)
            if not os.path.isdir(chapter_path):
                continue

            # Sort images by the first number found in the filename
            images = sorted(
                os.listdir(chapter_path),
                key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0
            )

            previous_chunk = None  # to hold content spanning pages

            for img_file in images:
                img_path = os.path.join(chapter_path, img_file)
                print(f"Processing {img_path} ...")
                page_chunks = call_gemini(img_path)

                for chunk in page_chunks:
                    heading = chunk["heading"]
                    content = chunk["content"]

                    if heading == "UNSPECIFIED HEADING" and previous_chunk:
                        # Continuation of previous chunk
                        previous_chunk["content"] += " " + content
                    else:
                        # Store previous chunk if exists
                        if previous_chunk:
                            all_data.append({
                                "id": str(uuid.uuid4()),
                                "subject": subject,
                                "book": book,
                                "chapter": chapter,
                                "heading": previous_chunk["heading"],
                                "content": previous_chunk["content"]
                            })
                        previous_chunk = {"heading": heading, "content": content}

            # Append the last chunk of the chapter
            if previous_chunk:
                all_data.append({
                    "id": str(uuid.uuid4()),
                    "subject": subject,
                    "book": book,
                    "chapter": chapter,
                    "heading": previous_chunk["heading"],
                    "content": previous_chunk["content"]
                })

# ==========================
# Save to JSON
# ==========================
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_data, f, ensure_ascii=False, indent=2)

# ==========================
# Store in ChromaDB
# ==========================
client = chromadb.PersistentClient(VECTOR_DB_DIR)
collection = client.get_or_create_collection(
    name="mcq_rag_db",
    metadata={"hnsw:space": "cosine"}
)

for item in all_data:
    collection.add(
        documents=[item["content"]],
        metadatas=[{
            "id": item["id"],
            "subject": item["subject"],
            "book": item["book"],
            "chapter": item["chapter"],
            "heading": item["heading"]
        }],
        ids=[item["id"]]
    )

print("Processing completed! JSON saved and vector database updated.")
