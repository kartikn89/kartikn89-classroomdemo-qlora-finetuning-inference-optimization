
from pathlib import Path
from pypdf import PdfReader


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"


def extract_pdf(pdf_path):
    """Extract text from a PDF, preserving page boundaries."""

    reader = PdfReader(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        extracted_pages.append(
            f"\n\n--- PAGE {page_number} ---\n\n{page_text}"
        )

    return extracted_pages, len(reader.pages)


def main():

    # Create output directory if it does not exist
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {RAW_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files\n")

    total_pages = 0
    total_characters = 0

    for pdf_path in pdf_files:

        print(f"Processing: {pdf_path.name}")

        pages, page_count = extract_pdf(pdf_path)

        extracted_text = "".join(pages)

        output_path = CLEAN_DIR / f"{pdf_path.stem}.txt"

        output_path.write_text(
            extracted_text,
            encoding="utf-8"
        )

        character_count = len(extracted_text)

        total_pages += page_count
        total_characters += character_count

        print(f"  Pages: {page_count}")
        print(f"  Characters: {character_count}")
        print(f"  Output: {output_path}\n")

    print("Extraction complete")
    print("-------------------")
    print(f"PDF files: {len(pdf_files)}")
    print(f"Total pages: {total_pages}")
    print(f"Total characters: {total_characters}")


if __name__ == "__main__":
    main()
