# SEBI Regulatory Compliance Q&A Assistant
## Assignment 1B — Domain LLM Adaptation & Production Optimization

**Project status:** Planning  
**Selected enterprise variant:** Variant 3 — Regulatory Compliance Q&A Assistant  
**Selected regulatory corpus:** Securities and Exchange Board of India (SEBI)  
**Assignment:** Assignment 1B  
**Total marks:** 15

---

## 1. Project objective

Build a small domain-specific regulatory Q&A assistant using SEBI regulatory documents. The assignment workflow is:

1. Collect and clean a regulatory document corpus.
2. Load a base language model and record baseline responses.
3. Create an instruction-response dataset from the cleaned corpus.
4. Fine-tune the base model using QLoRA.
5. Compare the fine-tuned model with the baseline.
6. Evaluate decoding strategies, speculative decoding and 4-bit quantization.
7. Measure inference performance and estimate serving cost.

This is an educational prototype. Answers must be grounded in the collected source documents. Do not present generated answers as authoritative legal or compliance advice.

## 2. Scope and source-selection approach

The selected domain is SEBI regulation and securities-market compliance.

Potential document areas include:
- Listing Obligations and Disclosure Requirements (LODR).
- Prohibition of Insider Trading (PIT).
- Other relevant SEBI regulations or circulars, subject to availability and suitability.

The corpus must contain at least five domain-specific PDFs, as required by Part A. Prefer official SEBI-hosted documents. Record each document's title, issuing body, URL, publication/update date (where available), and retrieval date.

Do not assume that sample statements in the assignment are current law. Verify answers against the actual collected documents and preserve regulation/section references when present.

## 3. Definition of done and marking checklist

### Part A — Domain data collection and baseline (2 marks)

#### A1. Domain data collection and cleaning (1 mark)
- [ ] Collect at least five SEBI regulatory PDFs.
- [ ] Extract text page by page.
- [ ] Save each document as a separate `.txt` file under `domain_corpus/`.
- [ ] Apply and justify a minimum-length filter.
- [ ] Deduplicate using a stated method (initial implementation: exact-file hashing; assess repeated-page handling if feasible).
- [ ] Retain English-language documents using a named language-detection library.
- [ ] Report corpus statistics before and after each cleaning step.
- [ ] Identify which cleaning step reduced the corpus most and explain why.

#### A2. Baseline model output (1 mark)
- [ ] Load the selected base model in BF16, if supported by the lab GPU.
- [ ] Run three SEBI-domain prompts without a system prompt.
- [ ] Save the three baseline outputs.
- [ ] Report parameter count, decoder-layer count, hidden size and vocabulary size.

### Part B — QLoRA instruction fine-tuning (5 marks)

#### B1. Instruction dataset creation (2 marks)
- [ ] Create instruction-response pairs using only cleaned corpus text.
- [ ] Save `instruction_dataset.jsonl` with `instruction` and `response` fields.
- [ ] Record dataset size and average tokens per example.
- [ ] Include the exact synthetic-generation prompt if an external LLM is used.
- [ ] Show five sample instruction-response pairs.
- [ ] Create a fixed-seed 80% training / 20% evaluation split and report counts.

#### B2. QLoRA fine-tuning (2 marks)
- [ ] Use Transformers, PEFT and bitsandbytes with a 4-bit base model.
- [ ] Select and document one prescribed adapter configuration:
  - Adapter A: rank 8, alpha 16, `q_proj` and `v_proj`.
  - Adapter B: rank 16, alpha 32, `q_proj` and `v_proj`.
  - Adapter C: rank 32, alpha 32, `q_proj`, `v_proj` and `o_proj`.
- [ ] Use an SFT setup compatible with the selected model's instruction/chat format.
- [ ] Record batch size, learning rate, epochs/steps and maximum sequence length.
- [ ] Save the trained adapter.

#### B3. Evaluation and comparative analysis (1 mark)
- [ ] Run the same three prompts against the fine-tuned adapter.
- [ ] Present baseline and adapter outputs side by side.
- [ ] Discuss correctness, regulatory terminology, completeness and hallucinations.

### Part C — Inference optimization and production metrics (8 marks)

#### C1. Decoding strategies and sampling (3 marks)
- [ ] Run greedy decoding, beam search, top-k, top-p and temperature sampling.
- [ ] Use the same three prompts and `max_new_tokens=150`.
- [ ] For temperature scaling, compare three documented temperature values.
- [ ] Save generated text and generation-time or tokens-per-second measurements.
- [ ] Complete the comparison table.
- [ ] Write an approximately 100-word deployment recommendation supported by observed outputs.

#### C2. Speculative decoding (2 marks)
- [ ] Select a smaller draft model compatible with the target model.
- [ ] Verify both models can fit in GPU memory simultaneously.
- [ ] Run speculative decoding on the same prompts.
- [ ] Record throughput/latency and quality observations.
- [ ] If the lab/model combination does not support it, record the exact limitation and the attempted alternative. Never invent benchmark results.

#### C3. 4-bit quantization and production cost (3 marks)
- [ ] Load the base model using 4-bit NF4 quantization and BF16 compute where supported.
- [ ] Benchmark the same ten SEBI-domain prompts using the best decoding strategy from C1.
- [ ] Record peak VRAM and throughput for BF16, 4-bit NF4, and 4-bit plus speculative decoding.
- [ ] Calculate cost per million generated tokens using the assignment's hourly rate for the actual GPU:
  `cost_per_1M = (1,000,000 / throughput_tokens_per_second) / 3600 * hourly_rate`
- [ ] Write a 2–3 sentence deployment recommendation based on measured cost and quality trade-offs.

## 4. Planned project structure

```text
sebi-regulatory-qlora/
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
│   ├── baseline_outputs.json
│   ├── adapter_outputs.json
│   ├── decoding_results.json
│   └── benchmark_results.csv
└── models/
    └── qlora_adapter/
```

Large base-model weights should not be copied into the submission unless explicitly required. Keep source PDFs and extracted text organised so that each text file can be traced to its source.

## 5. Environment checks before model selection

Run these checks in the lab before selecting the model or installing packages:

```python
import sys
import torch

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory (GB):",
          round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    print("BF16 supported:", torch.cuda.is_bf16_supported())
```

Also record versions of `transformers`, `peft`, `bitsandbytes`, `accelerate` and (if used) `trl`. Confirm that the selected model can load and generate before beginning fine-tuning.

## 6. Implementation principles

- Keep the Python code beginner-readable and notebook-oriented.
- Use small, sequential cells with explanations of what each cell does.
- Prefer simple functions and standard libraries over unnecessary abstractions.
- Run each section and inspect its output before moving on.
- Save intermediate outputs so that a later failure does not erase completed work.
- Keep prompts fixed when comparing model configurations.
- Record actual measurements only. Label failed or skipped experiments clearly.
- Distinguish corpus-grounded answers from assumptions or general model knowledge.

## 7. Submission checklist

- [ ] Jupyter notebook (`.ipynb`) with outputs for Parts A–C.
- [ ] HTML export of the notebook with outputs visible.
- [ ] Final `instruction_dataset.jsonl`.
- [ ] At least five cleaned `.txt` files in `domain_corpus/`.
- [ ] Detailed inferences, observations, prompts, hyperparameters and benchmark settings included in the notebook.

## 8. Experiment log

Record actual values as experiments are completed. Do not fill these fields with estimates presented as measurements.

| Experiment | Configuration | Result / observation | Status |
|---|---|---|---|
| Base model | To be selected after lab inspection | | Not started |
| BF16 baseline | Three fixed prompts | | Not started |
| QLoRA | One adapter configuration | | Not started |
| Decoding | Five strategies | | Not started |
| Speculative decoding | Compatible draft + target model | | Not started |
| 4-bit NF4 | Ten fixed prompts | | Not started |
| Production cost | Assignment hourly rate for actual GPU | | Not started |
