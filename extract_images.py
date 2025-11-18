import os
from pdf2image import pdfinfo_from_path, convert_from_path
import time

DATA_DIR = "data"          # Folder containing subject folders (physics, maths, sat)
IMAGE_DIR = "images0"       # Output folder for all images

os.makedirs(IMAGE_DIR, exist_ok=True)


def extract_pdf_pages(pdf_path, output_folder):
    """
    Converts a PDF to images ONE PAGE AT A TIME to prevent MemoryError.
    This is the safest method for large PDFs (200–600 pages).
    """

    print(f"\nConverting PDF → images: {pdf_path}")

    # Create folder for this book
    os.makedirs(output_folder, exist_ok=True)

    # Get PDF metadata (total pages)
    try:
        info = pdfinfo_from_path(pdf_path)
        total_pages = info["Pages"]
    except Exception as e:
        print(f"❌ Could not read PDF info: {e}")
        return

    print(f"   ➤ Total pages: {total_pages}")

    # Process pages one by one
    for page_number in range(1, total_pages + 1):

        img_path = os.path.join(output_folder, f"page_{page_number}.png")

        # Skip if already extracted
        if os.path.exists(img_path):
            print(f"Page {page_number}/{total_pages} already exists — skipping")
            continue

        print(f"Extracting page {page_number}/{total_pages}...")

        try:
            # Load ONE page only (prevents large RAM usage)
            images = convert_from_path(
                pdf_path,
                dpi=150,  # reduce DPI to avoid huge images (150 is enough for OCR)
                first_page=page_number,
                last_page=page_number,
                fmt="png"
            )

            # Save page image
            images[0].save(img_path, "PNG")

        except Exception as e:
            print(f"Failed to extract page {page_number}: {e}")
            continue

        # Optional: small delay to avoid thread overload on Windows
        time.sleep(0.02)

    print(f"   ✔ Completed: {pdf_path}")


def process_all_pdfs():
    print("🚀 Starting PDF → Image extraction...")

    for subject in os.listdir(DATA_DIR):
        subject_path = os.path.join(DATA_DIR, subject)
        if not os.path.isdir(subject_path):
            continue

        print(f"\nSubject: {subject}")

        # Create subject output folder
        subject_out = os.path.join(IMAGE_DIR, subject)
        os.makedirs(subject_out, exist_ok=True)

        for pdf_file in os.listdir(subject_path):
            if not pdf_file.lower().endswith(".pdf"):
                continue

            pdf_path = os.path.join(subject_path, pdf_file)
            book_name = os.path.splitext(pdf_file)[0]

            book_out = os.path.join(subject_out, book_name)

            # If folder exists AND contains images → skip
            if os.path.exists(book_out) and len(os.listdir(book_out)) > 0:
                print(f"✔ Skipping already processed book: {book_out}")
                continue

            extract_pdf_pages(pdf_path, book_out)

    print("\nAll PDFs processed successfully!")


if __name__ == "__main__":
    process_all_pdfs()
