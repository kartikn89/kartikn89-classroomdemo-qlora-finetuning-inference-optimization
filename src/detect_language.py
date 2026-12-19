
from pathlib import Path
from langdetect import detect, DetectorFactory
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
REPORT_DIR = PROJECT_ROOT / "reports"

# Make language detection reproducible
DetectorFactory.seed = 42

MIN_LANGUAGE_CHARACTERS = 100


def detect_page_language(text):
    """Detect the language of a page."""

    try:
        return detect(text)
    except Exception:
        return "unknown"


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    txt_files = list(CLEAN_DIR.glob("*.txt"))

    language_records = []
    total_pages = 0
    english_pages = 0
    non_english_pages = 0
    unknown_pages = 0

    for file_path in txt_files:

        text = file_path.read_text(encoding="utf-8")

        pages = text.split("--- PAGE ")

        for page in pages:

            if not page.strip():
                continue

            total_pages += 1

            # Remove page number/header from the extracted content
            page_text = page.split("\n", 1)[-1].strip()

            if len(page_text) < MIN_LANGUAGE_CHARACTERS:
                language = "unknown"
            else:
                language = detect_page_language(page_text)

            if language == "en":
                english_pages += 1
            elif language == "unknown":
                unknown_pages += 1
            else:
                non_english_pages += 1

            language_records.append({
                "document": file_path.name,
                "language": language,
                "character_count": len(page_text)
            })

    results = pd.DataFrame(language_records)

    results.to_csv(
        REPORT_DIR / "language_detection_report.csv",
        index=False
    )

    print("LANGUAGE DETECTION SUMMARY")
    print("=" * 50)
    print(f"Pages inspected: {total_pages}")
    print(f"English pages: {english_pages}")
    print(f"Non-English pages: {non_english_pages}")
    print(f"Unknown pages: {unknown_pages}")

    print("\nLanguage distribution:")
    print(results["language"].value_counts())

    print(f"\nReport saved to: {REPORT_DIR / 'language_detection_report.csv'}")


if __name__ == "__main__":
    main()
