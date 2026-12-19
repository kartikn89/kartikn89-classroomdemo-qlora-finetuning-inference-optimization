# Part B3: Fine-Tuned Model Evaluation

## Evaluation Method

The fine-tuned Qwen2.5-1.5B-Instruct model was evaluated using the same three domain-specific prompts used during baseline evaluation. Greedy decoding was applied with a maximum generation length of 200 tokens.

## Observations

| Evaluation prompt | Observation |
|---|---|
| Board composition under SEBI LODR | The model confused LODR requirements with depository regulations and generated potentially unrelated director qualification requirements. |
| Responsibilities of an AMC | The model generated broadly relevant responsibilities, but the answer lacked precise regulatory provisions and source-grounded details. |
| Obligations of a stockbroker | The model generated generic compliance and customer-protection principles without identifying specific SEBI obligations. |

## Discussion

The fine-tuned model demonstrated some familiarity with financial regulatory terminology. However, its responses did not consistently reflect the specific requirements of the SEBI regulations.

The board composition response demonstrated regulatory confusion and unsupported claims. The AMC response was more relevant but remained generic, while the stockbroker response lacked specific regulatory detail.

The results indicate that fine-tuning on a relatively small dataset of 74 instruction-response pairs provides limited domain adaptation. The model's fluent responses should not be interpreted as evidence of factual accuracy.

For regulatory applications, fine-tuning should be complemented by retrieval-augmented generation, source citations and factual validation against official regulatory documents.
