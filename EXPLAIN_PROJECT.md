# Explain your project in an interview

## 30-second introduction

I built a knowledge assistant that answers questions from uploaded documents. It finds relevant passages, generates an answer with citations, and checks the answer against the passages. The app also remembers recent conversation turns and lets users manage documents.

## Walk through the code

| File | What to say |
|---|---|
| `app.py` | The Streamlit screen handles uploads, chat and sidebar controls. |
| `knowledge_assistant/core.py` | This reads documents, splits text and searches the FAISS index. It also calls Groq. |
| `knowledge_assistant/workflow.py` | LangGraph connects retrieval, answering and verification. It can retry once. |
| `knowledge_assistant/reranking.py` | An optional model compares each passage with the question and sorts the results. |
| `knowledge_assistant/memory.py` | This collects the last two conversation turns for follow-up questions. |
| `knowledge_assistant/history.py` | SQLite saves conversations so they can be reopened. |
| `tests/test_core.py` | Tests check the main pieces using small stand-ins for the models. |

## Explain the flow

1. A user uploads a document.
2. The app splits it into passages and makes numerical embeddings.
3. FAISS finds passages with similar meaning. Keyword search also helps find exact terms.
4. If enabled, the reranker sorts the passages again using the question and each passage together.
5. Groq writes an answer using the retrieved passages. A second call reviews it.
6. The app displays the answer, sources and agent activity.

## Questions you might get

**What is RAG?** Retrieval-augmented generation supplies relevant document passages to a language model before it answers.

**Why use FAISS?** It efficiently finds vectors similar to the question's vector.

**Why use LangGraph?** It makes the steps and retry condition explicit.

**Is it fully local?** The index and chat history are local. Generation uses Groq and sends questions and retrieved passages to its service.

**What does memory do?** The last two turns help interpret follow-up questions. The sidebar can turn this off.

**What would you improve?** I would measure retrieval quality on a set of questions with known answers and compare results with and without reranking.

## Calculator

`knowledge_assistant/calculator.py` routes explicit math questions to a calculator. Groq translates a question into an expression and Python evaluates supported operations. Basic numeric expressions skip the model. The app displays the expression so the user can check it.

For standard deviation, the user can request population or sample statistics. Standard scaling uses population statistics and handles each column separately.
