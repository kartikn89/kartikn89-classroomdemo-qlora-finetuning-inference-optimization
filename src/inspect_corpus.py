
from pathlib import Path
from pypdf import PdfReader
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_pdf(pdf_path):
    """Inspect extracted text quality at page level."""

    reader = PdfReader(pdf_path)

    page_records = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        page_records.append({
            "document": pdf_path.stem,
            "page_number": page_number,
            "character_count": len(text),
            "word_count": len(text.split()),
            "is_empty": len(text.strip()) == 0
        })

    return page_records

def inspect_short_pages(results):

    short_pages = results[results["character_count"] < 100]

    print("\nSHORT PAGE INSPECTION")
    print("=" * 75)

    for _, row in short_pages.iterrows():

        pdf_path = RAW_DIR / f"{row['document']}.pdf"
        reader = PdfReader(pdf_path)

        page = reader.pages[int(row["page_number"]) - 1]
        text = page.extract_text() or ""

        print(f"\nDocument: {row['document']}")
        print(f"Page: {row['page_number']}")
        print(f"Characters: {len(text)}")
        print(f"Content: {repr(text[:200])}")


def main():

    all_pages = []

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    for pdf_path in pdf_files:
        print(f"Inspecting: {pdf_path.name}")

        page_records = inspect_pdf(pdf_path)
        all_pages.extend(page_records)

    results = pd.DataFrame(all_pages)

    inspect_short_pages(results)

    print("\nPAGE QUALITY SUMMARY")
    print("=" * 75)

    print(f"Total pages: {len(results):,}")
    print(f"Empty pages: {results['is_empty'].sum():,}")

    print("\nCharacter count distribution:")
    print(
        results["character_count"].describe(
            percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
        ).round(2)
    )

    print("\nPages with fewer than 100 characters:")
    print(
        results[results["character_count"] < 100]
        [["document", "page_number", "character_count"]]
        .to_string(index=False)
    )

    # Save page-level inspection results
    output_dir = PROJECT_ROOT / "reports"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "page_quality_report.csv"

    results.to_csv(output_path, index=False)

    print(f"\nPage-level report saved to: {output_path}")


if __name__ == "__main__":
    main()
