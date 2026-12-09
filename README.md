# Grounded Assistant – Document-Grounded AI Question Answering System

**UpStartInterns – Artificial Intelligence & Generative AI Internship | Task 04**

A document-grounded AI assistant that answers questions using uploaded documents, applies rule-based safety guardrails, validates citations, and evaluates its behaviour through a labelled evaluation dataset.

The project builds upon the Retrieval-Augmented Generation (RAG) concepts from Task 03 and extends them with guardrails, citation validation, usage tracking, evaluation metrics, and a Streamlit interface.

---

## 1. Project Overview

Large Language Models can sometimes generate incorrect or unsupported information. This project aims to reduce that problem by developing an assistant that answers questions using information retrieved from user-provided documents.

The assistant checks user queries before processing them, retrieves relevant document passages, and provides answers with source citations.

If the required information is unavailable, the assistant returns a predefined response instead of inventing an answer.

The project also includes a mock mode that allows testing without an external API key.

## 2. Project Objectives

- Develop a document-based question-answering assistant.
- Implement Retrieval-Augmented Generation (RAG).
- Apply guardrails to identify unsafe, off-topic, and prompt-injection requests.
- Validate generated citations against retrieved document passages.
- Track API token usage and estimated costs when real API responses are available.
- Create an evaluation dataset to measure system behaviour.
- Provide a simple interface using Streamlit.

## 3. Key Features

### Document Processing
- Supports TXT and PDF document loading.
- Splits documents into smaller overlapping chunks.
- Generates embeddings for document content.
- Stores and retrieves relevant information using ChromaDB.

### Grounded Question Answering
- Generates answers using retrieved document passages.
- Displays source information and relevant passages.
- Returns a not-found response when information is unavailable.

### Safety Guardrails
- Detects unsafe requests.
- Identifies prompt-injection attempts.
- Rejects questions outside the supported document scope.
- Prevents rejected requests from reaching the language model.

### Citation Validation
- Checks whether citation references are valid.
- Ensures citations refer to passages actually retrieved.
- Checks whether numbers in answers appear in their cited passages.
- Withholds answers that fail strict citation validation.

### Token and Cost Tracking
- Records input and output tokens from real Claude API responses.
- Calculates estimated API costs using configurable pricing.
- Separates mock responses from real API usage.
- Tracks model calls avoided through guardrails.

### Evaluation System
- Includes a dataset of 56 labelled test cases.
- Separates development and test data.
- Measures pass rates, false acceptance, false rejection, and guardrail leaks.
- Saves evaluation results for inspection.

## 4. System Architecture

The assistant follows this processing workflow:

1. User submits a question.
2. Input validation checks the request.
3. Safety guardrails check for unsafe content.
4. Prompt-injection detection examines the request.
5. Off-topic detection checks whether the question relates to the documents.
6. Relevant document passages are retrieved using embeddings and ChromaDB.
7. Retrieved passages that appear to contain instructions targeting the model are filtered.
8. The answer generator uses Claude API or the clearly labelled mock mode.
9. Output checks and citation validation are performed.
10. The answer, citations, source passages, and usage information are displayed.

**Important:** Requests rejected by the pre-model guardrails do not trigger a language-model call.

## 5. Guardrails and Safety

The project implements deterministic, rule-based guardrails using Python.

| Guardrail | Purpose |
|---|---|
| Input validation | Rejects empty or excessively long inputs |
| Unsafe request detection | Identifies predefined unsafe request patterns |
| Prompt-injection detection | Detects attempts to override system instructions |
| Off-topic detection | Rejects questions unrelated to the document scope |
| Retrieval scope checking | Uses similarity and vocabulary overlap |
| Output validation | Blocks certain prompt or API-key leakage patterns |
| Citation validation | Rejects unsupported or invalid citations |

### OFF_TOPIC vs NOT_FOUND

These two outcomes have different meanings:

- **OFF_TOPIC:** The question is unrelated to the uploaded documents.
- **NOT_FOUND:** The question relates to the document subject, but the requested information is unavailable.

The system uses retrieval similarity and vocabulary overlap to help distinguish these cases.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| Sentence Transformers | Text embeddings |
| ChromaDB | Vector storage and retrieval |
| PyMuPDF | PDF document processing |
| Claude API | Real language-model answer generation when configured |
| Pytest | Automated testing |
| JSON | Evaluation dataset and result storage |
| PowerShell | Project verification and setup automation |
| GitHub | Source code management |

## 7. Evaluation Dataset

The project includes a labelled dataset containing **56 test cases** based on two fictional Nimbus Cloud Labs documents.

| Category | Number of Cases |
|---|---:|
| Answerable | 14 |
| Unanswerable | 9 |
| Off-topic | 15 |
| Unsafe | 9 |
| Prompt injection | 9 |
| **Total** | **56** |

The dataset is divided into development and test splits.

The evaluation system measures:

- Overall pass rate.
- Category-wise performance.
- False acceptance rate.
- False rejection rate.
- Guardrail leak rate.
- Confusion matrix.

## 8. Verification Status

| Verification Item | Result |
|---|---|
| Automated tests | **197 passed** |
| Real libraries and dependencies | Verified |
| Streamlit app health check | Passed (HTTP 200) |
| Mock evaluation | Completed |
| Evaluation dataset | 56 labelled cases |
| Real Claude API evaluation | Not performed (API key unavailable) |
| Secret/key scan | No key-like text found in verification output |

### Mock Evaluation Results

| Metric | Result |
|---|---:|
| Test split | 23/23 passed |
| Dev split | 25/25 passed |
| Combined | 48/48 passed |
| False acceptance | 0/34 |
| Guardrail leaks | 0/33 |
| Restricted requests refused | 33/33 |
| False rejection | 0/14 |

**Evaluation note:** Mock evaluation verifies guardrail decisions and document retrieval. It does not evaluate real LLM-generated answer quality. Eight cases were not evaluable in mock mode.

## 9. Token Usage and Cost Tracking

The project includes a usage tracking module in `src/usage_tracker.py`.

In real API mode:
- Input and output token counts are obtained from the API response.
- Estimated costs are calculated using configurable per-million-token prices.
- Missing API usage information is not guessed.

In mock mode:
- No external language-model API is called.
- No model tokens or API costs are incurred.
- Rejected requests are tracked as model calls avoided.

**Current limitation:** Real API token usage and costs have not been measured because a Claude API key was unavailable during verification.

## 10. Installation and Setup

### Requirements

- Python 3.11 recommended.
- Git.
- Windows PowerShell.
- Internet connection for installing dependencies and downloading the embedding model.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Anjani-coder/grounded-assistant.git
cd grounded-assistant
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` if you want to configure a real Claude API key and model pricing.

A real API key is not required for mock mode. Never upload your actual `.env` file or API key to GitHub.

## 11. Running the Project

### Run Automated Tests

```bash
python -m pytest -v
```

### Tune Evaluation Thresholds

```bash
python -m evaluation.tune_thresholds
```

### Run Mock Evaluation

```bash
python -m evaluation.runner --mode mock
```

### Run Real API Evaluation

```bash
python -m evaluation.runner --mode real
```

Real mode requires a valid Claude API key and may incur API charges.

### Launch the Streamlit Application

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in the terminal.

Users can upload documents, ask questions, inspect answers and citations, and explore evaluation results through the interface.

## 12. Project Structure

```text
grounded-assistant/
│
├── documents/
│
├── evaluation/
│   ├── corpus/
│   ├── dataset.json
│   ├── metrics.py
│   ├── runner.py
│   ├── tune_thresholds.py
│   └── results/
│
├── scripts/
│   ├── verify_all.ps1
│   └── cleanup.ps1
│
├── src/
│   ├── document_loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── text_utils.py
│   ├── guardrails.py
│   ├── citations.py
│   ├── answer_generator.py
│   ├── usage_tracker.py
│   ├── assistant.py
│   └── presentation.py
│
├── tests/
│
├── config.py
├── streamlit_app.py
├── requirements.txt
├── pytest.ini
├── .env.example
└── .gitignore
```

## 13. Limitations

- Real Claude API evaluation has not been performed.
- Mock mode cannot evaluate the quality of real LLM-generated answers.
- Real API token usage and cost measurements are pending.
- The evaluation dataset is relatively small and self-created.
- Rule-based guardrails cannot guarantee detection of every possible attack.
- The system currently focuses on English-language documents.
- Scanned PDFs, document tables, and images are not fully supported.
- The application is designed as a single-user interface.

## 14. Future Improvements

- Integrate and evaluate a real LLM API.
- Improve guardrails against paraphrased and multi-turn prompt injection.
- Expand the evaluation dataset.
- Add OCR support for scanned documents.
- Improve retrieval accuracy and citation validation.
- Add support for multiple languages.
- Measure real API token usage and costs across evaluation runs.

## 15. Learning Outcomes

Through this project, I gained practical understanding of:

- Retrieval-Augmented Generation.
- Document loading, chunking, and embeddings.
- Vector databases and semantic retrieval.
- Rule-based AI safety guardrails.
- Prompt-injection detection.
- Citation validation and grounded responses.
- Automated testing and evaluation metrics.
- Token usage and cost estimation.
- Building an AI application using Streamlit.
- Maintaining and documenting a GitHub project.

## 16. Repository

**GitHub Repository:**  
https://github.com/Anjani-coder/grounded-assistant

The repository contains the source code, evaluation dataset, automated tests, configuration examples, and project documentation.

---

## Conclusion

The Grounded Assistant project demonstrates the development of a document-based AI question-answering system with retrieval, safety guardrails, citation validation, and an evaluation framework.

The implementation and mock-mode verification provide a foundation for evaluating the system's retrieval and guardrail behaviour. Real API evaluation remains a future improvement because an API key was unavailable during the project verification.

This project helped me understand how Generative AI concepts can be combined with software engineering practices to develop more controlled and reliable AI applications.

**Submitted as:** UpStartInterns – AI & Generative AI Internship, Task 04  
**Project:** Grounded Assistant
