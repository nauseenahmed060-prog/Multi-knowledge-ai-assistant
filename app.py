from pathlib import Path

import streamlit as st

from knowledge_assistant.calculator import looks_like_calculation, calculator_result
from knowledge_assistant.history import ChatHistory
from knowledge_assistant.memory import recent_context
from knowledge_assistant.reranking import Reranker
from knowledge_assistant.core import Embedder, KnowledgeAssistant, Groq, VectorStore, read_document

st.set_page_config(page_title="Local Knowledge Assistant", layout="wide")
st.title("Local Knowledge Assistant")
st.caption("Document retrieval · Groq generation · Evidence review")


@st.cache_resource
def get_store():
    store = VectorStore(Embedder(), Path(__file__).parent / "data" / "index")
    store.load()
    return store


@st.cache_resource
def get_reranker():
    return Reranker()


store = get_store()
with st.sidebar:
    st.header("Knowledge base")
    files = st.file_uploader("Upload PDF, TXT or Markdown", type=["pdf", "txt", "md"],
                             accept_multiple_files=True)
    if st.button("Add or update documents", disabled=not files):
        try:
            chunks = [chunk for file in files
                      for chunk in read_document(file.name, file.getvalue())]
            with st.spinner("Updating index"):
                store.add_documents(chunks)
            st.success("Documents updated")
        except Exception as exc:
            st.error(str(exc))
    st.write(f"Indexed chunks: {len(store.chunks)}")
    for name in store.documents():
        left, right = st.columns([3, 1])
        left.write(name)
        if right.button("Remove", key=f"remove_{name}"):
            try:
                store.remove_document(name)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    st.caption("Uploading the same filename updates that document.")
    model = st.text_input("Groq model", "openai/gpt-oss-120b")
    st.caption("Relevant excerpts are sent to Groq for answers and evidence review.")
    k = st.slider("Retrieved excerpts", 1, 10, 4)
    use_reranker = st.checkbox("Improve passage ranking", value=False,
                               help="Downloads a small model on first use.")
    use_memory = st.checkbox("Use recent conversation", value=True,
                             help="Uses the last two turns for follow-up questions.")

history = ChatHistory(Path(__file__).parent / "data" / "chat_history.sqlite3")
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = history.create()

with st.sidebar:
    st.header("Conversations")
    if st.button("New conversation"):
        st.session_state.conversation_id = history.create()
        st.rerun()
    conversations = dict(history.list_conversations())
    ids = list(conversations)
    selected = st.selectbox("Chat history", ids,
                            index=ids.index(st.session_state.conversation_id),
                            format_func=lambda ident: conversations[ident])
    if selected != st.session_state.conversation_id:
        st.session_state.conversation_id = selected
        st.rerun()

messages = history.messages(st.session_state.conversation_id)


def show_result(result):
    st.write(result["answer"])
    if result.get("trace"):
        with st.expander("Agent activity"):
            for step in result["trace"]:
                st.write(step)
    if result["sources"]:
        with st.expander("Sources"):
            for i, source in enumerate(result["sources"], 1):
                st.markdown(f"**[{i}] {source['source']} · page {source['page']}**")
                st.text(source["text"])
        if result.get("review"):
            with st.expander("Evidence review"):
                st.write(result["review"])


for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.write(message["text"])
        else:
            show_result(message["result"])

if question := st.chat_input("Ask about your documents"):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Running the agent workflow"):
                if looks_like_calculation(question):
                    result = calculator_result(question, Groq(model), store)
                else:
                    ranker = get_reranker() if use_reranker else None
                    context = recent_context(messages) if use_memory else ""
                    result = KnowledgeAssistant(store, Groq(model)).answer(
                        question, k, memory=context, reranker=ranker)
            show_result(result)
            history.append(st.session_state.conversation_id, [
                {"role": "user", "text": question}, {"role": "assistant", "result": result}])
        except Exception as exc:
            st.error(f"Could not complete the request. Check the values and Groq connection. {exc}")
