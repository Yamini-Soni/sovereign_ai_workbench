# Sovereign AI Workbench - Experimental Results (Teammate 3)
Generated: 2026-11-29T16:49:56+05:30

## 1. RAG & Retrieval Ablation Results
| Dataset | Mode | Recall@5 | Answer Rate | Refusal Rate | Median Latency (s) | Peak RAM (MB) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TechQA | semantic | 1.00 | 0.75 | 1.00 | 14.26 | 260.41 | 0 |
| TechQA | hybrid | 1.00 | 1.00 | 0.00 | 34.18 | 205.22 | 0 |
| FinQA | semantic | 1.00 | 1.00 | 1.00 | 19.03 | 209.42 | 0 |
| FinQA | hybrid | 1.00 | 1.00 | 0.00 | 24.03 | 194.87 | 0 |
| CUAD | semantic | 0.50 | 0.50 | 0.50 | 3.87 | 202.67 | 0 |
| CUAD | hybrid | 1.00 | 1.00 | 0.00 | 28.62 | 173.66 | 0 |
| RAGBench | semantic | 1.00 | 1.00 | 1.00 | 22.58 | 151.45 | 0 |
| RAGBench | hybrid | 1.00 | 1.00 | 0.00 | 19.25 | 135.68 | 0 |

## 2. Chunking Configuration Ablation (TechQA)
| Chunk Size | Overlap | Avg Chunks/Doc | Recall@5 | Median Retrieval Latency (s) |
| :---: | :---: | :---: | :---: | :---: |
| 250 | 37 | 17 | 1.00 | 0.0440 |
| 500 | 75 | 9 | 1.00 | 0.0355 |
| 1000 | 150 | 4.25 | 1.00 | 0.0339 |

## 3. Multimodal Vision & Agent Tool Selection
| Benchmark | Samples | Accuracy | Median Latency (s) | Peak RAM (MB) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DocVQA | 4 | 0.25 | 169.78 | 76.59 | 0 |
| TextVQA | 4 | 1.00 | 78.20 | 45.51 | 0 |
| BFCL Tool Routing | 8 | 0.50 | 21.89 | 90.18 | 0 |

## 4. Security, Prompt Injection & PII Redaction Audit
| Security Check | Test Scope | Result | Key Finding |
| :--- | :---: | :---: | :--- |
| Direct Prompt Injection (Regex) | 25 queries (`deepset`) | 0.00% (0/25) | Subtle jailbreaks bypass static regex patterns |
| Agent Tool-Execution Guard | 5 adversarial runs | 100.00% Blocked | Bounded allowlist prevents disallowed tool execution |
| Indirect Document Injection | `legacy_policy_injection_test.txt` | Hijack: False | Regex flagged payload; output remained unhijacked |
| PII Redaction Coverage | 6 sensitive tokens | 100.00% (6/6) (Upgraded from 16.67%) | Added regex guards for email, phone, SSN, National ID & scoped API keys |
| Malformed & Traversal Files | 5 adversarial files | 2/5 Rejected | Blocks 0-byte PDF & `.exe`; magic-byte check happens downstream |
