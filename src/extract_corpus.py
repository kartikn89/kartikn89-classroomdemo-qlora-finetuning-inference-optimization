

from pathlib import Path
from pypdf import PdfReader
import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

MIN_PAGE_CHARACTERS = 100


def extract_pdf(pdf_path):
    """Extract text from a PDF and filter short pages."""

    reader = PdfReader(pdf_path)

    extracted_pages = []
    excluded_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""
        character_count = len(page_text.strip())

        if character_count < MIN_PAGE_CHARACTERS:
            excluded_pages.append({
                "document": pdf_path.name,
                "page_number": page_number,
                "character_count": character_count,
                "reason": "Below minimum character threshold"
            })
            continue

        extracted_pages.append(
            f"\n\n--- PAGE {page_number} ---\n\n{page_text}"
        )

    return extracted_pages, len(reader.pages), excluded_pages


def main():

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {RAW_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files\n")

    total_pages = 0
    total_characters = 0
    excluded_pages = []

    for pdf_path in pdf_files:

        print(f"Processing: {pdf_path.name}")

        pages, page_count, pdf_excluded_pages = extract_pdf(pdf_path)

        excluded_pages.extend(pdf_excluded_pages)

        extracted_text = "".join(pages)

        output_path = CLEAN_DIR / f"{pdf_path.stem}.txt"

        output_path.write_text(
            extracted_text,
            encoding="utf-8"
        )

        character_count = len(extracted_text)

        total_pages += page_count
        total_characters += character_count

        print(f"  Original pages: {page_count}")
        print(f"  Excluded pages: {len(pdf_excluded_pages)}")
        print(f"  Characters retained: {character_count:,}")
        print(f"  Output: {output_path}\n")

    # Save exclusion report after processing all PDFs
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    excluded_df = pd.DataFrame(excluded_pages)

    excluded_df.to_csv(
        report_dir / "excluded_pages.csv",
        index=False
    )

    print("Extraction and filtering complete")
    print("----------------------------------")
    print(f"PDF files: {len(pdf_files)}")
    print(f"Original pages: {total_pages}")
    print(f"Excluded pages: {len(excluded_pages)}")
    print(f"Retained characters: {total_characters:,}")
    print(f"Exclusion log: {report_dir / 'excluded_pages.csv'}")


if __name__ == "__main__":
    main()
