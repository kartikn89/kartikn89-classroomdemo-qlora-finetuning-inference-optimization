
from pathlib import Path
import pandas as pd
from pypdf import PdfReader
from pandas.errors import EmptyDataError


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
REPORT_DIR = PROJECT_ROOT / "reports"


def read_report(report_name, columns):
    """Read a CSV report, treating an empty file as a report with no rows."""

    report_path = REPORT_DIR / report_name

    if not report_path.exists():
        raise FileNotFoundError(
            f"Required report is missing: {report_path}. "
            "Run the corpus pipeline script that creates this report first."
        )

    try:
        return pd.read_csv(report_path)
    except EmptyDataError:
        # Some pandas versions cannot read a zero-byte CSV file.
        return pd.DataFrame(columns=columns)


def main():

    # Original corpus statistics
    original_pdfs = list(RAW_DIR.glob("*.pdf"))

    original_pages = 0
    original_characters = 0

    for pdf_path in original_pdfs:

        reader = PdfReader(pdf_path)

        original_pages += len(reader.pages)

        for page in reader.pages:
            text = page.extract_text() or ""
            original_characters += len(text)

    # Final cleaned corpus statistics
    clean_files = list(CLEAN_DIR.glob("*.txt"))

    retained_pages = 0
    final_characters = 0
    final_words = 0

    for file_path in clean_files:

        text = file_path.read_text(encoding="utf-8")

        retained_pages += text.count("--- PAGE ")
        final_characters += len(text)
        final_words += len(text.split())

    # Read cleaning reports
    excluded_df = read_report(
        "excluded_pages.csv",
        ["document", "page_number", "character_count", "reason"]
    )
    duplicate_df = read_report(
        "duplicate_pages.csv",
        ["document", "duplicate_of", "hash"]
    )
    language_df = read_report(
        "language_detection_report.csv",
        ["document", "language", "character_count"]
    )

    length_removed = len(excluded_df)
    duplicate_removed = len(duplicate_df)

    non_english_removed = len(
        language_df[language_df["language"] != "en"]
    )

    total_removed = (
        length_removed
        + duplicate_removed
        + non_english_removed
    )

    # Consolidated summary
    summary = {
        "original_pdf_count": len(original_pdfs),
        "original_page_count": original_pages,
        "original_character_count": original_characters,
        "pages_removed_by_length_filter": length_removed,
        "duplicate_pages_removed": duplicate_removed,
        "non_english_pages_removed": non_english_removed,
        "total_pages_removed": total_removed,
        "final_document_count": len(clean_files),
        "final_page_count": retained_pages,
        "final_character_count": final_characters,
        "final_word_count": final_words
    }

    print("\nCONSOLIDATED CORPUS STATISTICS")
    print("=" * 55)

    for metric, value in summary.items():
        print(f"{metric:<40} {value:>12,}")

    # Save consolidated report
    summary_df = pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"]
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "corpus_statistics.csv"

    summary_df.to_csv(output_path, index=False)

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
