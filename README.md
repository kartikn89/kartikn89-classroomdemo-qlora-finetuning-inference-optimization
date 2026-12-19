# SEBI Regulatory Compliance Q&A Assistant

A classroom project for **Assignment 1B: Domain LLM Adaptation & Production Optimization**.

This project explores adapting an instruction-tuned language model to answer questions about Securities and Exchange Board of India (SEBI) regulations using a small collection of regulatory documents.

> **Note:** This is an educational prototype. Its outputs are not legal, investment, or compliance advice. Answers should be checked against the original SEBI documents.

## Project objectives

1. Collect and clean a small corpus of SEBI regulatory PDFs.
2. Create an instruction-response dataset grounded only in the cleaned corpus.
3. Record baseline responses from a base language model.
4. Fine-tune the model using QLoRA.
5. Compare baseline and fine-tuned outputs.
6. Experiment with decoding strategies, speculative decoding, and 4-bit quantization.
7. Measure inference performance and estimate serving cost.

## Regulatory domain

The selected domain is **SEBI regulatory compliance**. Candidate topics include:

- SEBI (Listing Obligations and Disclosure Requirements) Regulations (LODR).
- SEBI (Prohibition of Insider Trading) Regulations (PIT).
- Other relevant SEBI regulations and circulars selected for the corpus.

The final corpus will use official SEBI documents where available. Each document should be traceable to its title, source URL, and publication or update date where provided.

## Assignment structure

| Part | Work | Marks |
|---|---|---:|
| A | Domain data collection, cleaning, and baseline model output | 2 |
| B | Instruction dataset creation, QLoRA fine-tuning, and evaluation | 5 |
| C | Decoding strategies, speculative decoding, quantization, and production metrics | 8 |
| **Total** | | **15** |

## Repository structure

The structure will be expanded as implementation progresses.

```text
.
├── README.md
├── PROJECT_PLAN.md
├── EXPERIMENT_LOG.md
├── regulatory_compliance_qlora.ipynb
├── regulatory_compliance_qlora.html
├── instruction_dataset.jsonl
├── domain_corpus/
│   ├── source_pdfs/
│   └── *.txt
├── outputs/
└── models/
    └── qlora_adapter/
```

## Environment

The institute's Prayogshala/Kubeflow GPU environment was unavailable due to GPU allocation constraints. The institute has advised students to use Google Colab when a GPU is unavailable.

The actual Colab GPU, Python version, CUDA version, and library versions will be recorded in the notebook after environment validation. Model and training settings will be selected based on the available hardware.

## Expected deliverables

- Jupyter notebook (`.ipynb`) containing the work for Parts A–C and visible outputs.
- HTML export of the notebook.
- `instruction_dataset.jsonl` used for fine-tuning.
- Cleaned `.txt` files in `domain_corpus/`.
- Supporting experiment results and documentation.

Colab-based submissions must also include the institute-required screenshot showing Prayogshala GPU unavailability.

## Working approach

This project is being developed incrementally:

- Keep the Python code straightforward and readable.
- Explain implementation choices and important steps.
- Run and verify each section before moving to the next.
- Record actual training and benchmark results; do not invent measurements.
- Keep prompts and benchmark settings consistent when comparing configurations.
- Preserve source references so generated regulatory answers can be checked against the documents.

## Instruction dataset generation

Run `uv run --active python src/generate_instruction_dataset.py` to create
`data/instruction_dataset.jsonl`. The script scans the five cleaned documents
by page marker, looks for a short list of regulatory topics, and keeps only
source sentences that contain explicit requirement language such as “shall”
or “must”. Each response is an extract from its cited source; the script does
not use an external language model or add facts from outside the documents.

The script also writes `reports/instruction_dataset_validation.csv` with the
source file, page, excerpt, and question, plus
`reports/instruction_dataset_statistics.csv` with per-document counts, word
count averages, and duplicate checks. The question wording is generated from
simple templates, so examples are extractive and can sound repetitive. Topic
matching is deliberately conservative: it may produce fewer than 100 examples
when a topic has no clear matching requirement sentence. Review each cited
passage against the source document before using the data for fine-tuning.

## Status

**Current stage:** Project setup and environment validation.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the detailed requirements checklist and definition of done. Experiment results will be recorded in `EXPERIMENT_LOG.md` as they become available.
