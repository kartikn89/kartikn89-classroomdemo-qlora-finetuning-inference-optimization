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

# Manual review of the first generated set. Keys identify the document and
# original question; replacement wording is based only on its cited excerpt.
REVIEW_REWRITES = {
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding board of directors?"): "When an auditor proposes to resign, what must the Audit Committee or board do after receiving the auditor's information?",
    ("sebi_lodr_master_circular_2026.txt", "What does the circular require in relation to audit committee?"): "For the specified related party transactions below the stated threshold, what information must the listed entity provide for approval?",
    ("sebi_lodr_master_circular_2026.txt", "According to the circular, what must be observed for related party transactions?"): "How must each type of related party transaction with a single party be disclosed?",
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding material subsidiaries?"): "When a concern about a listed entity or material subsidiary may hamper an audit, what must the auditor and Audit Committee do?",
    ("sebi_lodr_master_circular_2026.txt", "According to the circular, what must be observed for annual report?"): "What value-chain disclosures must a listed company include in its Annual Report?",
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding shareholding pattern?"): "Which pledged shares and other encumbrances must listed entities disclose in the shareholding pattern?",
    ("sebi_lodr_master_circular_2026.txt", "According to the circular, what must be observed for stock exchanges?"): "Within what period was a listed entity with a prior listing agreement required to execute a fresh listing agreement?",
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding disclosures?"): "To what extent are the directions in the listed circulars rescinded by this Master Circular?",
    ("sebi_lodr_master_circular_2026.txt", "What does the circular require in relation to intimation?"): "After receiving an exchange's intimation about a non-compliant listed entity, what must the depositories do with the promoters' holdings?",
    ("sebi_lodr_master_circular_2026.txt", "According to the circular, what must be observed for website disclosures?"): "What must Stock Exchanges ensure about disclosed PAN numbers, and what shareholding data must depositories provide?",
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding financial results?"): "How must the formats of financial results be determined?",
    ("sebi_lodr_master_circular_2026.txt", "What does the circular require in relation to corporate governance?"): "What corporate-governance report must the listed entity submit, how often, and to whom?",
    ("sebi_lodr_master_circular_2026.txt", "What does the circular require in relation to voting?"): "Under what two conditions do shares underlying depository receipts form part of a listed entity's public shareholding?",
    ("sebi_lodr_master_circular_2026.txt", "According to the circular, what must be observed for dividend?"): "Which dividend decisions and related dates are included among the events listed in this excerpt?",
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding secretarial compliance report?"): "What must the Practicing Company Secretary certify in the annual secretarial compliance report?",
    ("sebi_lodr_master_circular_2026.txt", "According to the circular, what must be observed for disclosure timelines?"): "How frequently must the described sale of an associate stake or qualifying change in holding be disclosed?",
    ("sebi_lodr_master_circular_2026.txt", "What requirement does the circular set out regarding penalty and enforcement?"): "How does rescission affect prior rights, obligations, penalties, or proceedings under the rescinded circulars?",

    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding trustees?"): "For a mutual fund with an unlisted AMC, how must the trustee company's shareholding compare with the AMC's shareholding?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for investment manager?"): "What experience and minimum managed capital must the applicant PE or its manager have?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding risk management?"): "What risk-management framework must be in place, and what must it ensure about operational risks?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to valuation?"): "According to the excerpt, what methodology must be used to value gold?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for investment objectives?"): "What changes must be made to existing schemes to align them with the listed scheme categories?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for annual reporting?"): "What does the excerpt say must be provided in ESG schemes' Annual Report?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding daily requirements?"): "How often and where must ETFs and Index Funds disclose Tracking Error?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for total expense ratio?"): "How and where must AMCs disclose each scheme's Total Expense Ratio?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding net asset value (NAV)?"): "What exit option and minimum period must unitholders receive in the stated circumstances?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding distribution of income?"): "What does the excerpt state about the investment focus of a Dividend Yield Fund?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for benchmarking?"): "How must AMCs present scheme performance in relation to benchmark returns?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding advertisements?"): "Which advertisement code must a Category 2 EOP comply with?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to disclosures?"): "How often and where must the AMC disclose NAV?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to redemption?"): "When does the excerpt say that no redemption load may be charged?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for offer document?"): "What disclosures about derivatives and their risks must the offer document contain?",
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for cut-off times?"): "What is the cut-off time for crediting funds to the respective scheme's bank account?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding swing pricing?"): "When does the swing pricing framework apply after a scheme has been announced for winding up?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to sponsor responsibilities?"): "From which funds must scheme-related expenses and distributor commissions be paid, and subject to what limit?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding scheme information document?"): "What two parts must an Offer Document contain, and what information does each part incorporate?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to expenses?"): "What expense information must the SID and advertisements disclose for a Fund of Funds scheme?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to key information memorandum?"): "What must be disclosed on the front page of the Key Information Memorandum for debt schemes?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What requirement does the circular set out regarding portfolio disclosure?"): "What must be disclosed along with the portfolio disclosure of debt passive schemes?",
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to half-yearly reporting?"): "Who must verify the physical gold and silver underlying Gold/Silver ETF units, and to whom must the verification be reported and how often?",

    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding client obligations?"): "Which stock brokers must be inspected irrespective of when they were last inspected, according to this criterion?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What does the circular require in relation to handling of client funds?"): "For what purposes may a stock broker not use client funds and securities?",
    ("sebi_stock_brokers_master_circular_2025.txt", "According to the circular, what must be observed for handling of client securities?"): "What inspection consequence applies to stock brokers with adverse high-risk internal-audit observations?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding margin requirements?"): "What inspection consequence applies when a stock broker has overnight margin-shortage disablement for more than two days?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What does the circular require in relation to settlement?"): "What clearing arrangement were existing cash-segment brokers below the stated net-worth requirement required to make by September 30, 2019?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What does the circular require in relation to order handling?"): "What ownership and director conditions are stated for the described conversion to a corporate entity?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding order handling?"): "What ownership and director conditions are stated for the described conversion to a corporate entity?",
    ("sebi_stock_brokers_master_circular_2025.txt", "According to the circular, what must be observed for contract notes?"): "Within what time after a contract is executed must a member broker issue the contract note to the client?",
    ("sebi_stock_brokers_master_circular_2025.txt", "According to the circular, what must be observed for KYC requirements?"): "Which KYC template must registered intermediaries use as Part I of the AOF?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding internal audit?"): "How often must the member carry out a complete internal audit, and who may conduct it?",
    ("sebi_stock_brokers_master_circular_2025.txt", "According to the circular, what must be observed for complaint handling?"): "What kinds of triggers may lead to a special-purpose or limited inspection of a broker?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding investor grievances?"): "Which parameters must be considered when designating a stock broker as a QSB?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What does the circular require in relation to client identification?"): "When and to whom must a broker disclose the information referred to in the excerpt?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What does the circular require in relation to net worth?"): "How must the specified net worth for members of commodity derivatives exchanges be computed?",
    ("sebi_stock_brokers_master_circular_2025.txt", "According to the circular, what must be observed for segregation of funds and securities?"): "To which segments and product classes does the client-level collateral segregation and monitoring framework apply?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What does the circular require in relation to stock exchange reporting?"): "What must Stock Exchanges verify before admitting an applicant as a member, and what declaration must they submit?",
    ("sebi_stock_brokers_master_circular_2025.txt", "According to the circular, what must be observed for inspection?"): "What inspection policy must Stock Exchanges or Clearing Corporations formulate, and how often?",
    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding compliance officer duties?"): "Which CXO-level roles must be designated to manage the listed key risks, and what is each responsible for?",

    ("sebi_portfolio_managers_master_circular_2025.txt", "What requirement does the circular set out regarding portfolio manager responsibilities?"): "How must an entity seeking registration as a Portfolio Manager submit its application?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "What does the circular require in relation to client obligations?"): "How often must Portfolio Managers reconcile client-wise funds with the funds in the specified bank account?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "What does the circular require in relation to disclosure document?"): "What disclosures must Portfolio Managers provide in the Disclosure Document?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "According to the circular, what must be observed for disclosure document?"): "What must Portfolio Managers provide in their Disclosure Document, and under which regulations?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "What requirement does the circular set out regarding client agreement?"): "On what terms may a Portfolio Manager invest in derivatives for a client?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "What does the circular require in relation to fees and charges?"): "For the specified new clients charged performance fees, what fee illustrations must the agreement annexure contain?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "According to the circular, what must be observed for performance reporting?"): "How must Portfolio Managers disclose portfolio performance for the past three years?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "What requirement does the circular set out regarding investment approach?"): "What additional layer of broadly defined investment themes must Portfolio Managers adopt alongside the Investment Approach?",
    ("sebi_portfolio_managers_master_circular_2025.txt", "What does the circular require in relation to audit requirements?"): "Which client-fund and securities management activities must Portfolio Managers maintain an audit trail for?",

    ("sebi_non_convertible_securities_master_circular_2025.txt", "What requirement does the circular set out regarding issuer responsibilities?"): "After validating an undertaking with the depository, what must the stock exchange share with the issuer's sponsor bank?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "What does the circular require in relation to debenture trustee duties?"): "When informing debenture trustees about payment status, what related intimation must the issuer give them?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "According to the circular, what must be observed for disclosure requirements?"): "Who decides whether to disclose the estimated cut-off yield on the EBP platform after issue closure?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "What requirement does the circular set out regarding listing requirements?"): "Which types of securities or instruments are covered by the rescission described in the excerpt?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "What does the circular require in relation to interest payments?"): "What methodology must be followed to calculate interest or dividend payments in a leap year?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "According to the circular, what must be observed for redemption?"): "When must redemption proceeds be paid if a debt security's maturity date falls on a Sunday or holiday?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "What requirement does the circular set out regarding credit rating?"): "What qualities must the credit enhancement support have, and what must the CRA verify about the support provider?",
    ("sebi_non_convertible_securities_master_circular_2025.txt", "What does the circular require in relation to stock exchange intimation?"): "For the described applications, what must the SCSB do on the stock exchange bidding platform and in the investor's account?",
}

REVIEW_REMOVALS = {
    ("sebi_lodr_master_circular_2026.txt", "What does the circular require in relation to related party matters?"),
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to asset management company?"),
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for annual reporting?"),
    ("sebi_mutual_funds_master_circular_2026.txt", "According to the circular, what must be observed for subscription?"),
    ("sebi_mutual_funds_master_circular_2026.txt", "What does the circular require in relation to segregated portfolio?"),
    ("sebi_stock_brokers_master_circular_2025.txt", "What requirement does the circular set out regarding reporting requirements?"),
}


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

    reviewed_examples = []
    rewritten_count = 0
    removed_count = 0
    for example in all_examples:
        review_key = (example["source_filename"], example["instruction"])
        if review_key in REVIEW_REMOVALS:
            removed_count += 1
            continue
        if review_key in REVIEW_REWRITES:
            example["instruction"] = REVIEW_REWRITES[review_key]
            rewritten_count += 1
        reviewed_examples.append(example)

    # Do not let two documents produce the same question.
    unique_examples = []
    seen_instructions = set()
    for example in reviewed_examples:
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
    stats_rows.extend([
        {"metric": "questions_retained", "value": len(unique_examples)},
        {"metric": "questions_rewritten", "value": rewritten_count},
        {"metric": "examples_removed", "value": removed_count},
    ])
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
