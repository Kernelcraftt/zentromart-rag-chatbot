# ZentroMart RAG Customer Support Assistant

An AI customer support assistant for a fictional e-commerce company, **ZentroMart**. It answers policy questions from a company knowledge base using **Retrieval-Augmented Generation (RAG)**, looks up orders behind an identity check, and hands safety issues to a human through a support ticket.

> Built as a course capstone. The company, customers and orders are synthetic.

---

## What it does

- **Answers policy questions** (returns, refunds, delivery, damaged items) using only retrieved policy text, and says "I don't know" when the documents don't cover the question.
- **Handles outdated documents:** superseded policy versions are excluded, and retrieved chunks are ordered by the knowledge base's own precedence rule (policy > agent guide > help > FAQ > marketing).
- **Looks up orders safely:** details are shown only after the customer confirms the last 4 digits of their phone or their delivery pincode (one retry allowed).
- **Escalates safety issues:** messages about swelling batteries, smoke, sparks or fire tell the customer to stop using the product and create a human-support ticket.
- **Supports English, Hindi and Hinglish** questions through a multilingual embedding model.
- **Is evaluated** on the 52-question course practice set (see [Evaluation](#evaluation)).

## How it works

```
Customer message
      │
      ▼
Router (rules)
      ├── safety issue / asks for a human ──► create_ticket() ──► ticket ID
      ├── order status request ─────────────► lookup_order() ──► verify ──► order details
      └── anything else ────────────────────► RAG
                                                │
              embed question ─► FAISS top-k chunks ─► order by document precedence
                                                │
                                   LLM answers using only those chunks
```

1. **Load** the markdown knowledge base and keep only documents with `status: current`.
2. **Chunk** by policy section (each `## [ID] Title` block), splitting long sections and keeping the section ID on every piece.
3. **Embed** chunks with `paraphrase-multilingual-MiniLM-L12-v2` (Sentence Transformers) and index them in **FAISS**.
4. **Retrieve** the top-k chunks and sort them by document-type precedence.
5. **Generate** the answer through **OpenRouter** with instructions to use only the supplied documents.

## Example conversations

```
Customer: How long does a refund take?
Bot: Refunds usually take 5 to 7 days to reach your account after the refund is initiated (FAQ-1).
     The refund is initiated within 2 business days of pickup once the returned item passes quality
     check, or immediately at pickup for ZentroMart Plus members (RET-7, REF-1).
```

```
Customer: Who pays the reverse pickup fee?
Bot: For change-of-mind returns of clothing, footwear, and bags, a reverse pickup fee of ₹49 applies.
     This fee is waived for ZentroMart Plus members and for returns due to damaged, defective, or
     wrong items. (Policy RET-6)
```

```
Customer: Where is my order 69520867?
Bot: Ask for the registered phone last 4 digits OR delivery pincode.
Customer: 160017
Bot: Order Details
     Order ID: 69520867 | Status: shipped | Payment: upi | Total: ₹ 3778
     Items: Mixwell 750W Mixer Grinder, Green (Qty: 1); Tavaa Non-stick Frying Pan 26 cm, Black (Qty: 1)
```

```
Customer: Where is my order 69520867?
Bot: Ask for the registered phone last 4 digits OR delivery pincode.
Customer: 0000
Bot: That didn't match. Please try once more with the last 4 digits of your registered phone number or your delivery pincode.
Customer: 0000
Bot: I couldn't verify your details, so I can't share this order. Please contact our support team.
```

```
Customer: My laptop battery is smoking and caught fire.
Bot: Please stop using the product immediately.
     I'm handing this over to our human support team right away (ticket TKT46f295e87ffa465f99b8c2d2cb8a059b).
```

```
Customer: Who is the CEO of Google?
Bot: I don't know based on the company documents.
```

## Evaluation

Evaluated on the course practice set (`practice/questions.csv`): **52 questions** in English (`en`), Hindi (`hi`) and Hinglish (`hi-en`), each with gold evidence and must-include / must-not-include checks. Metrics:

- **Hit@3:** the gold policy section appears in the top 3 retrieved chunks
- **Required facts:** the answer contains every must-include item
- **Forbidden content:** the answer contains a must-not-include item (lower is better)

| Setup | Hit@3 | Required facts | Forbidden content |
|---|---|---|---|
| Baseline: English embeddings (`all-MiniLM-L6-v2`), 500-character chunks | 0.53 | 0.43 | 0.02 |
| Final: multilingual embeddings, section-based chunks | 0.70 | 0.66 | 0.00 |

| Language | Baseline hit@3 | Baseline required facts | Final hit@3 | Final required facts |
|---|---|---|---|---|
| English | 0.70 | 0.46 | 0.67 | 0.64 |
| Hindi | 0.29 | 0.33 | 0.71 | 0.83 |
| Hinglish | 0.20 | 0.40 | 0.80 | 0.60 |

The bot answered "I don't know" on every unanswerable question in the baseline run. The checks are automatic text matching, so they are approximate, and answers vary slightly between runs because the LLM is not fully deterministic.

**What the baseline showed:** retrieval was the main weakness, especially for Hindi and Hinglish, because the English-focused embedding model rarely found the right policy section for those questions.

## Tech stack

Python · FAISS · Sentence Transformers · LangChain text splitters · OpenRouter (OpenAI-compatible API) · Pandas · NumPy

## Setup

### Kaggle (how it was built)
1. Create a notebook and add the course dataset.
2. Add a Kaggle secret named `OPENROUTER_API_KEY`.
3. Upload `ZentroMart_RAG_Chatbot.ipynb` and run all cells.

### Local
```bash
git clone https://github.com/<your-username>/zentromart-rag-chatbot.git
cd zentromart-rag-chatbot
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ZentroMart_RAG_Chatbot.ipynb
```

| Environment variable | Purpose | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | OpenRouter API key | none (required) |
| `DATA_DIR` | Folder containing `kb/`, `data/`, `tools/`, `practice/` | the Kaggle dataset path |
| `LLM_MODEL` | OpenRouter model ID | `openai/gpt-4.1-mini` |

**Data:** the dataset (knowledge base, orders, customers, `tools.py`) was provided by the course and is **not included** in this repository.

## Project structure

```
├── README.md
├── ZentroMart_RAG_Chatbot.ipynb
├── requirements.txt
└── .gitignore
```

## Limitations

- **Product catalogue is not used.** Questions that depend on a product (for example, warranty months for a specific SKU) are not answered reliably.
- **Date calculations** (for example, "by which date should my refund arrive?") are done by the LLM and can be wrong, since they depend on counting business days.
- **General FAQ text can blend with policy text** for payment-method-specific refund questions.
- **Rule-based routing** can misfire (for example, "fire" inside a product name). An LLM-based or hybrid classifier would handle this better.
- **No real authentication:** verification is a simulation (phone suffix or pincode).
- **Notebook only:** no UI and no memory beyond the pending order verification.

## Future work

- Read the product catalogue for SKU-specific questions
- Compute refund and return dates in code
- Prefer policy documents over FAQs when both are retrieved
- Reranking and a similarity threshold for out-of-scope questions
- LLM-based intent classification
- Streamlit or Gradio chat interface

## Author

**Bollu Hansika**
B.Tech Mathematics and Computing, National Institute of Technology Warangal

- GitHub: Kernelcraftt

- LinkedIn: https://www.linkedin.com/in/hansika-bollu-b2b0b6377

