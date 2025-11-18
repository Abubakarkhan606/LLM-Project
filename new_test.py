import os
import json
import re
import uuid
import dotenv
import chromadb
import google.generativeai as genai
from time import sleep

dotenv.load_dotenv()

# ==========================
# CONFIG
# ==========================
IMAGE_DIR = "test_data"
OUTPUT_JSON = "gemini_chunk_test.json"
VECTOR_DB_DIR = "test_vectordb"
MODEL_NAME = "gemini-2.5-flash"

# Load all Gemini keys dynamically
API_KEYS = [v for k, v in os.environ.items() if k.startswith("GEMINI_KEY_") and v.strip()]
if not API_KEYS:
    raise ValueError("No API keys found starting with 'GEMINI_KEY_' in .env!")

current_key_index = 0
genai.configure(api_key=API_KEYS[current_key_index])

# ---------------------- ChromaDB init ----------------------
client = chromadb.PersistentClient(VECTOR_DB_DIR)
collection = client.get_or_create_collection(
    name="mcq_rag_db",
    metadata={"hnsw:space": "cosine"}
)

# =======================================================
# SWITCH API KEY
# =======================================================
def switch_api_key():
    global current_key_index
    current_key_index = (current_key_index + 1) % len(API_KEYS)
    new_key = API_KEYS[current_key_index]

    print(f"\nSwitching to API Key #{current_key_index + 1}")
    genai.configure(api_key=new_key)
    sleep(1)


# =======================================================
# CLEAN TEXT
# =======================================================
def clean_text(t: str):
    t = re.sub(r"\n+", " ", t)
    t = re.sub(r"\t+", " ", t)
    t = re.sub(r" {2,}", " ", t)
    return t.strip()


# =======================================================
# MAIN OCR PROMPTS (two-stage)
# =======================================================
PROMPT_COPY = """
You are an OCR text extractor for academic textbooks.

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

PROMPT_SUMMARIZE = """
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


# =======================================================
# JSON EXTRACTION
# =======================================================
def extract_json(text):
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except:
        pass

    m = re.search(r"(\[[\s\S]*?\]|\{[\s\S]*?\})", text)
    if m:
        try:
            return json.loads(m.group(1))
        except:
            pass

    return {}


# =======================================================
# NORMALIZE
# =======================================================
def normalize_page_output(parsed):

    if isinstance(parsed, list):
        cleaned = []
        for chunk in parsed:
            if isinstance(chunk, dict):
                cleaned.append({
                    "heading": chunk.get("heading", "").strip(),
                    "content": clean_text(chunk.get("content", ""))
                })
        return cleaned

    if isinstance(parsed, dict):
        return [{
            "heading": parsed.get("heading", "").strip(),
            "content": clean_text(parsed.get("content", ""))
        }]

    return []


# =======================================================
# OCR SINGLE PAGE
# =======================================================
def ocr_single_page(image_path):

    while True:
        try:
            model = genai.GenerativeModel(MODEL_NAME)
            img = genai.upload_file(image_path)

            response = model.generate_content(
                [PROMPT_COPY, img],
                request_options={"timeout": 240}
            )

            raw = response.text.strip()
            print("Raw OCR output:")
            print(raw)

            if "copyright" in raw.lower() or "refuse" in raw.lower():
                raise ValueError("COPYRIGHT_BLOCK")

            parsed = extract_json(raw)
            return normalize_page_output(parsed)

        except Exception as e:
            err = str(e)

            if "429" in err or "quota" in err.lower():
                print("Quota exceeded → switching API key…")
                switch_api_key()
                continue

            if "COPYRIGHT_BLOCK" in err or "output 4" in err.lower():
                print("Copyright detected → summarizing")

                try:
                    response = model.generate_content(
                        [PROMPT_SUMMARIZE, img],
                        request_options={"timeout": 400}
                    )
                    parsed = extract_json(response.text.strip())
                    return normalize_page_output(parsed)

                except:
                    return []

            if "500" in err or "503" in err:
                print("Gemini server error → retrying…")
                sleep(2)
                continue

            print("Fatal OCR error:", err)
            return []


# =======================================================
# PROCESS ALL IMAGES  (THIS PART UPDATED)
# =======================================================
def process_all_images():
    all_entries = []
    prev_heading = None
    prev_content = ""

    for subject in os.listdir(IMAGE_DIR):
        subject_path = os.path.join(IMAGE_DIR, subject)
        if not os.path.isdir(subject_path):
            continue

        print(f"\nSubject: {subject}")

        for book in os.listdir(subject_path):
            book_path = os.path.join(subject_path, book)

            if not os.path.isdir(book_path):
                continue

            print(f"Book: {book}")

            pages = sorted([
                os.path.join(book_path, f)
                for f in os.listdir(book_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

            for page_path in pages:
                filename = os.path.basename(page_path)

                m = re.match(r"page[_\- ]*([0-9]+)\.png$", filename, re.IGNORECASE)
                page_number = int(m.group(1)) if m else 0

                print(f"➡ Processing page {page_number}")

                results = ocr_single_page(page_path)

                for result in results:
                    heading = result["heading"]
                    content = result["content"]

                    if not content:
                        continue

                    if heading == "":
                        prev_content += "\n" + content
                        continue

                    if prev_heading is not None:
                        cid = str(uuid.uuid4())
                        entry = {
                            "id": cid,
                            "subject": subject,
                            "book": book,
                            "page": page_number - 1,
                            "heading": prev_heading,
                            "content": prev_content
                        }
                        all_entries.append(entry)

                        collection.add(
                            ids=[cid],
                            documents=[prev_content],
                            metadatas=[{
                                "subject": subject,
                                "book": book,
                                "heading": prev_heading,
                                "page": page_number - 1
                            }]
                        )

                    # ============================
                    # ✅ FIXED LINE — NOW INSIDE LOOP
                    # ============================
                    prev_heading = heading
                    prev_content = content
                    # ============================

    if prev_heading:
        cid = str(uuid.uuid4())
        entry = {
            "id": cid,
            "subject": subject,
            "book": book,
            "page": page_number,
            "heading": prev_heading,
            "content": prev_content
        }
        all_entries.append(entry)

        collection.add(
            ids=[cid],
            documents=[prev_content],
            metadatas=[{
                "subject": subject,
                "book": book,
                "heading": prev_heading,
                "page": page_number
            }]
        )

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_entries, f, indent=2, ensure_ascii=False)

    print("\nDONE — All pages processed successfully!")
    print(f"JSON saved at: {OUTPUT_JSON}")
    print(f"ChromaDB saved at: {VECTOR_DB_DIR}")


# =======================================================
# MAIN
# =======================================================
if __name__ == "__main__":
    process_all_images()
