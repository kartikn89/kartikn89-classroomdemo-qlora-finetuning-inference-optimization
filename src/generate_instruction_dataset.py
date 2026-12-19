"""Build a small extractive SEBI instruction dataset from the cleaned corpus."""

import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
OUTPUT_PATH = PROJECT_ROOT / "data" / "instruction_dataset.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports"

# Each topic must be present in the source paragraph before an example is made.
DOCUMENTS = [
    ("sebi_lodr_master_circular_2026.txt", 30, [
        ("board of directors", "board of directors"), ("audit committee", "audit committee"),
        ("nomination and remuneration committee", "nomination and remuneration committee"),
        ("stakeholders relationship committee", "stakeholders relationship committee"),
        ("risk management committee", "risk management committee"), ("independent director", "independent directors"),
        ("woman director", "woman director"), ("board meeting", "board meetings"),
        ("statutory audit", "statutory audit"), ("related party transaction", "related party transactions"),
        ("material subsidiary", "material subsidiaries"), ("secretarial audit", "secretarial audit"),
        ("annual report", "annual report"), ("business responsibility", "business responsibility"),
        ("shareholding pattern", "shareholding pattern"), ("corporate governance", "corporate governance"),
        ("stock exchange", "stock exchanges"), ("disclosure", "disclosures"),
        ("intimation", "intimation"), ("website", "website disclosures"),
        ("financial results", "financial results"), ("newspaper", "newspaper publication"),
        ("voting", "voting"), ("dividend", "dividend"), ("secretarial compliance", "secretarial compliance report"),
        ("investor grievance", "investor grievances"), ("related party", "related party matters"),
        ("compliance officer", "compliance officer"), ("timeline", "disclosure timelines"),
        ("penalty", "penalty and enforcement")
    ]),
    ("sebi_mutual_funds_master_circular_2026.txt", 30, [
        ("trustee", "trustees"), ("asset management company", "asset management company"),
        ("investment manager", "investment manager"), ("risk management", "risk management"),
        ("valuation", "valuation"), ("investment objective", "investment objectives"),
        ("scheme information document", "scheme information document"), ("key information memorandum", "key information memorandum"),
        ("offer document", "offer document"), ("portfolio disclosure", "portfolio disclosure"),
        ("half yearly", "half-yearly reporting"), ("annual report", "annual reporting"),
        ("daily", "daily requirements"), ("expenses", "expenses"), ("total expense ratio", "total expense ratio"),
        ("NAV", "net asset value (NAV)"), ("redemption", "redemption"),
        ("subscription", "subscription"), ("dividend", "distribution of income"),
        ("segregated portfolio", "segregated portfolio"), ("liquid scheme", "liquid schemes"),
        ("benchmark", "benchmarking"), ("advertisement", "advertisements"),
        ("investor complaint", "investor complaints"), ("custodian", "custodian responsibilities"),
        ("broker", "broker-related requirements"), ("disclosure", "disclosures"),
        ("cut-off time", "cut-off times"), ("swing pricing", "swing pricing"), ("sponsor", "sponsor responsibilities")
    ]),
    ("sebi_stock_brokers_master_circular_2025.txt", 20, [
        ("client", "client obligations"), ("client funds", "handling of client funds"),
        ("client securities", "handling of client securities"), ("risk disclosure", "risk disclosures"),
        ("margin", "margin requirements"), ("settlement", "settlement"),
        ("contract note", "contract notes"), ("order", "order handling"),
        ("record", "record keeping"), ("complaint", "complaint handling"),
        ("grievance", "investor grievances"), ("know your client", "client identification"),
        ("KYC", "KYC requirements"), ("internal audit", "internal audit"),
        ("net worth", "net worth"), ("segregation", "segregation of funds and securities"),
        ("reporting", "reporting requirements"), ("exchange", "stock exchange reporting"),
        ("inspection", "inspection"), ("compliance officer", "compliance officer duties")
    ]),
    ("sebi_portfolio_managers_master_circular_2025.txt", 10, [
        ("portfolio manager", "portfolio manager responsibilities"), ("client", "client obligations"),
        ("disclosure document", "disclosure document"), ("agreement", "client agreement"),
        ("fee", "fees and charges"), ("performance", "performance reporting"),
        ("custodian", "custody"), ("investment approach", "investment approach"),
        ("client portfolio", "client portfolio reporting"), ("audit", "audit requirements")
    ]),
    ("sebi_non_convertible_securities_master_circular_2025.txt", 10, [
        ("issuer", "issuer responsibilities"), ("debenture trustee", "debenture trustee duties"),
        ("disclosure", "disclosure requirements"), ("listing", "listing requirements"),
        ("record date", "record date"), ("interest", "interest payments"),
        ("redemption", "redemption"), ("credit rating", "credit rating"),
        ("security cover", "security cover"), ("stock exchange", "stock exchange intimation")
    ])
]

QUESTION_FORMS = [
    "What requirement does the circular set out regarding {topic}?",
    "What does the circular require in relation to {topic}?",
    "According to the circular, what must be observed for {topic}?",
]


def get_page_sections(text):
    """Return page number and paragraphs while keeping page boundaries."""

    sections = []
    matches = list(re.finditer(r"--- PAGE (\d+) ---", text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        page_text = text[match.end():end]
        for paragraph in re.split(r"\n\s*\n", page_text):
            paragraph = " ".join(paragraph.split())
            if paragraph:
                sections.append((int(match.group(1)), paragraph))
    return sections


def requirement_excerpt(paragraph):
    """Choose a source sentence containing an explicit regulatory requirement."""

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", paragraph)
    for sentence in sentences:
        sentence = sentence.strip()
        is_incomplete_list = bool(re.search(r":\s*[a-z]\.$", sentence, re.I))
        if (re.search(r"\b(shall|must|required to|is required|are required|should)\b", sentence, re.I)
                and re.search(r"[.!?;]$", sentence) and not is_incomplete_list):
            if 35 <= len(sentence) <= 1000:
                return sentence
    return ""


def make_examples(filename, quota, topics):
    source_path = CLEAN_DIR / filename
    if not source_path.exists():
        raise FileNotFoundError(f"Source document is missing: {source_path}")

    sections = get_page_sections(source_path.read_text(encoding="utf-8"))
    examples = []
    used_excerpts = set()

    for keyword, topic in topics:
        keyword_pattern = r"(?<!\w)" + re.escape(keyword).replace(r"\ ", r"\s+") + r"(?!\w)"
        for page_number, paragraph in sections:
            if not re.search(keyword_pattern, paragraph, re.I):
                continue
            excerpt = requirement_excerpt(paragraph)
            if (not excerpt or not re.search(keyword_pattern, excerpt, re.I)
                    or excerpt.lower() in used_excerpts):
                continue

            form = QUESTION_FORMS[len(examples) % len(QUESTION_FORMS)]
            instruction = form.format(topic=topic)

            examples.append({
                "instruction": instruction,
                "response": excerpt,
                "source_filename": filename,
                "source_page_number": page_number,
                "source_excerpt": excerpt,
            })
            used_excerpts.add(excerpt.lower())
            break

        if len(examples) >= quota:
            break

    return examples


def main():
    all_examples = []
    for filename, quota, topics in DOCUMENTS:
        examples = make_examples(filename, quota, topics)
        all_examples.extend(examples)
        print(f"{filename}: {len(examples)} examples (target {quota})")

    # Do not let two documents produce the same question.
    unique_examples = []
    seen_instructions = set()
    for example in all_examples:
        key = " ".join(example["instruction"].lower().split())
        if key not in seen_instructions:
            unique_examples.append(example)
            seen_instructions.add(key)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as output_file:
        for example in unique_examples:
            output_file.write(json.dumps({
                "instruction": example["instruction"],
                "response": example["response"],
            }, ensure_ascii=False) + "\n")

    validation_rows = [{
        "source_filename": example["source_filename"],
        "source_page_number": example["source_page_number"],
        "source_excerpt": example["source_excerpt"],
        "instruction": example["instruction"],
    } for example in unique_examples]
    pd.DataFrame(validation_rows, columns=[
        "source_filename", "source_page_number", "source_excerpt", "instruction"
    ]).to_csv(REPORT_DIR / "instruction_dataset_validation.csv", index=False)

    records_by_document = {}
    instruction_words = []
    response_words = []
    for example in unique_examples:
        instruction_words.append(len(example["instruction"].split()))
        response_words.append(len(example["response"].split()))
        records_by_document[example["source_filename"]] = records_by_document.get(example["source_filename"], 0) + 1

    duplicate_count = len(unique_examples) - len({
        " ".join(example["instruction"].lower().split()) for example in unique_examples
    })
    # Re-read each JSONL line and confirm its source excerpt occurs on its cited page.
    jsonl_records = []
    with OUTPUT_PATH.open(encoding="utf-8") as output_file:
        for line in output_file:
            jsonl_records.append(json.loads(line))
    jsonl_valid = len(jsonl_records) == len(unique_examples)
    for record in jsonl_records:
        jsonl_valid = jsonl_valid and set(record) == {"instruction", "response"}
        jsonl_valid = jsonl_valid and bool(record["instruction"].strip() and record["response"].strip())
    attribution_valid = len(validation_rows) == len(unique_examples)
    for row in validation_rows:
        source_text = (CLEAN_DIR / row["source_filename"]).read_text(encoding="utf-8")
        cited_pages = {}
        for page_number, paragraph in get_page_sections(source_text):
            cited_pages[page_number] = cited_pages.get(page_number, "") + " " + paragraph
        attribution_valid = attribution_valid and row["source_page_number"] in cited_pages
        # Confirm the excerpt is on that page (whitespace is normalized in the source extraction).
        if row["source_page_number"] in cited_pages:
            attribution_valid = attribution_valid and row["source_excerpt"] in cited_pages[row["source_page_number"]]
    stats_rows = [{"metric": "total_examples", "value": len(unique_examples)}]
    stats_rows.extend({"metric": f"examples_{filename}", "value": records_by_document.get(filename, 0)}
                      for filename, _, _ in DOCUMENTS)
    stats_rows.extend([
        {"metric": "average_instruction_word_count", "value": sum(instruction_words) / len(instruction_words) if instruction_words else 0},
        {"metric": "average_response_word_count", "value": sum(response_words) / len(response_words) if response_words else 0},
        {"metric": "duplicate_instruction_count", "value": duplicate_count},
        {"metric": "examples_with_source_attribution", "value": sum(bool(row["source_filename"] and row["source_excerpt"] and row["source_page_number"]) for row in validation_rows)},
        {"metric": "jsonl_syntax_and_fields_validated", "value": jsonl_valid},
        {"metric": "source_pages_and_excerpts_validated", "value": attribution_valid},
    ])
    pd.DataFrame(stats_rows).to_csv(REPORT_DIR / "instruction_dataset_statistics.csv", index=False)

    print(f"Generated {len(unique_examples)} examples; duplicate instructions: {duplicate_count}")
    print(f"Dataset: {OUTPUT_PATH}")
    print(f"Validation: {REPORT_DIR / 'instruction_dataset_validation.csv'}")
    print(f"Statistics: {REPORT_DIR / 'instruction_dataset_statistics.csv'}")


if __name__ == "__main__":
    main()
