# Local Knowledge Assistant

A retrieval-augmented generation (RAG) app with a sequential multi-agent workflow.

## How it works

1. PDF, Markdown and text files are split into overlapping chunks.
2. Sentence Transformers embeds chunks and FAISS stores normalized vectors locally.
3. A retrieval step selects relevant excerpts.
4. An answer agent uses Groq to draft a cited response.
5. A verification agent reviews the draft against the excerpts.

Streamlit provides the interface. The verifier's review is advisory and is displayed alongside the answer. The workflow uses separate model calls to the same Groq model.

## Run

Install Python 3.11 or 3.12. Create a key at https://console.groq.com/keys. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GROQ_API_KEY="your-groq-key"
python -m streamlit run app.py
```

Set the key in each new terminal session. The app sends retrieved excerpts to Groq for answer generation and evidence review. API usage is subject to Groq's pricing and limits.

Upload `data/example.md`, select **Add or update documents**, then ask “When does Cedar ship?” The index persists under `data/index`. Uploading a document with the same filename updates it. Use the sidebar to remove individual documents.

The first embedding run downloads the Sentence Transformers model. Groq generation requires an internet connection. Scanned PDFs without a text layer require OCR before upload.

## Tests

```bash
python -m pytest
```

Tests use lightweight stand-ins for the embedding model and LLM, so A Groq key is not required for tests.

## Layout

- `app.py` — Streamlit interface
- `knowledge_assistant/core.py` — ingestion, vector storage and agent workflow
- `tests/` — unit tests
- `data/example.md` — sample document

## VS Code

1. Open the `knowledge-assistant` folder in VS Code.
2. Install the recommended Python and Python Debugger extensions.
3. Run **Python: Select Interpreter** from the Command Palette and choose `.venv`.
4. Set `GROQ_API_KEY` in the terminal before launching the app.
5. Open **Run and Debug**, select **Run Knowledge Assistant**, and press F5.

You can also run `python -m streamlit run app.py` in the VS Code terminal after activating `.venv`.

## LangGraph and hybrid retrieval

The current workflow uses LangGraph to run hybrid retrieval, answer generation and evidence review. If the reviewer requests another search, the graph rewrites the query and retries once. Expand **Agent activity** under an answer to see the steps taken.

Hybrid search combines FAISS semantic rankings with BM25-style keyword rankings using reciprocal rank fusion. Source scores are fusion scores, not confidence percentages.

The app currently uses Groq for generation and review. Relevant excerpts and questions are sent to Groq. Set `GROQ_API_KEY` in your VS Code terminal before launching:

```bash
source .venv/bin/activate
export GROQ_API_KEY="your-key"
python -m streamlit run app.py
```

The existing FAISS index remains usable. No re-upload is required for this update. To install the new dependency in another environment, run `python -m pip install -r requirements.txt`.

## Saved conversations

Use **New conversation** or select a previous chat in the sidebar. Completed turns, including sources and reviews, are stored in `data/chat_history.sqlite3`. Chat history is local to this app and is not sent to Groq as conversational context.

## Follow-ups and reranking

**Use recent conversation** includes the last two turns in retrieval and answer generation. **Improve passage ranking** enables a Cross-Encoder that sorts extra retrieved passages. It is off by default and downloads its model on first use.

For an interview walkthrough, read `EXPLAIN_PROJECT.md`.

## Calculator

Ask a math question in chat. Examples

- Calculate profit and profit percentage if cost is 80 and selling price is 100.
- Calculate the population standard deviation of [2, 4, 6].
- Standard scale [1, 3, 5].
- Apply standard scaler to rows [[1, 10], [3, 20]].
- Calculate compound interest on 1000 at 5% annually for 3 years.
- Calculate the percentage from my transcript.pdf using total marks.

The calculator asks Groq to translate natural language into a supported math expression, then Python computes the result. Basic numeric expressions run directly. The answer shows the expression for checking. Standard scaling uses population standard deviation and scales each column of a table separately.

The tool supports arithmetic, common statistics, business formulas and selected math functions. It cannot solve every mathematical problem. Supply missing data or official grading rules when requested. Document extraction and formula selection can be mistaken, so check the expression and source values.
