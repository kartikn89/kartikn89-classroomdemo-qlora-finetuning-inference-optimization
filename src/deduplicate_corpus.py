from pathlib import Path
import hashlib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
REPORT_DIR = PROJECT_ROOT / "reports"


def calculate_hash(text):
    """Generate a SHA-256 hash for text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    txt_files = list(CLEAN_DIR.glob("*.txt"))

    seen_hashes = {}
    duplicate_records = []

    total_pages = 0
    duplicate_pages = 0

    for file_path in txt_files:

        text = file_path.read_text(encoding="utf-8")

        # Split extracted text using page markers
        pages = text.split("--- PAGE ")

        unique_pages = []

        for page in pages:

            if not page.strip():
                continue

            total_pages += 1

            page_hash = calculate_hash(page)

            if page_hash in seen_hashes:

                duplicate_pages += 1

                duplicate_records.append({
                    "document": file_path.name,
                    "duplicate_of": seen_hashes[page_hash],
                    "hash": page_hash
                })

            else:

                seen_hashes[page_hash] = file_path.name
                unique_pages.append("--- PAGE " + page)

        # Overwrite with unique pages only
        cleaned_text = "".join(unique_pages)

        file_path.write_text(
            cleaned_text,
            encoding="utf-8"
        )

    # Keep the report readable by pandas even when no pages are duplicated.
    duplicate_df = pd.DataFrame(
        duplicate_records,
        columns=["document", "duplicate_of", "hash"]
    )

    duplicate_df.to_csv(
        REPORT_DIR / "duplicate_pages.csv",
        index=False
    )

    print("DEDUPLICATION SUMMARY")
    print("=" * 50)
    print(f"Pages inspected: {total_pages}")
    print(f"Duplicate pages: {duplicate_pages}")
    print(f"Unique pages retained: {total_pages - duplicate_pages}")
    print(f"Report: {REPORT_DIR / 'duplicate_pages.csv'}")


if __name__ == "__main__":
    main()
