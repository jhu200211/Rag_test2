from operator import itemgetter
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import AIMessage, ChatMessage, HumanMessage, SystemMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredPowerPointLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langserve import RemoteRunnable


def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


def get_text(docs):
    doc_list = []
    for doc in docs:
        file_name = doc.name
        with open(file_name, "wb") as file:
            file.write(doc.getvalue())
            logger.info(f"Upload {file_name}")
        if ".pdf" in doc.name.lower():
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif ".docx" in doc.name.lower():
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        elif ".pptx" in doc.name.lower():
            loader = UnstructuredPowerPointLoader(file_name)
            documents = loader.load_and_split()
        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    chunks = text_splitter.split_documents(text)
    return chunks


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectordb = FAISS.from_documents(text_chunks, embeddings)
    return vectordb


def main():
    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon=":books:",
    )

    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "store" not in st.session_state:
        st.session_state["store"] = dict()

    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    with st.sidebar:
        uploaded_files = st.file_uploader(
            "Upload your file",
            type=["pdf", "docx", "pptx"],
            accept_multiple_files=True,
        )
        process = st.button("Process")

        if st.button("대화 초기화"):
            st.session_state.messages = []
            st.rerun()

    if process and uploaded_files:
        files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(files_text)
        vectorstore = get_vectorstore(text_chunks)
        retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"verbose": True})
        st.session_state["retriever"] = retriever
        st.session_state.processComplete = True

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    RAG_PROMPT_TEMPLATE = """당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI입니다.
검색된 문맥을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
답을 모른다면 모른다고 답변하세요.

Question: {question}
Context: {context}
History: {history}
Answer:"""

    print_history()

    if user_input := st.chat_input("메세지를 입력해 주세요."):
        add_history("user", user_input)
        st.chat_message("user").write(f"{user_input}")

        with st.chat_message("assistant"):
            llm = RemoteRunnable("https://unimpeded-stark-subpanel.ngrok-free.dev/llm/")
            chat_container = st.empty()

            history_text = (
                "\n".join(
                    f"{msg.role}: {msg.content}"
                    for msg in st.session_state.messages[:-1]
                )
                or "없음"
            )

            last_ai_msg = next(
                (
                    msg.content
                    for msg in reversed(st.session_state.messages[:-1])
                    if msg.role == "assistant"
                ),
                None,
            )

            if st.session_state.processComplete == True:
                prompt1 = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
                retriever = st.session_state["retriever"]

                rag_chain = (
                    {
                        "context": itemgetter("question") | retriever | format_docs,
                        "question": itemgetter("question"),
                        "history": lambda _: history_text,
                    }
                    | prompt1
                    | llm
                    | StrOutputParser()
                )

                answer = rag_chain.stream({"question": user_input})
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                add_history("assistant", "".join(chunks))

            else:
                # 번역 요청 여부 판별
                is_translate = any(k in user_input for k in ["번역", "영어로", "영어"])

                if is_translate and last_ai_msg:
                    messages = [
                        SystemMessage(
                            content="주어진 한국어 문장을 자연스러운 영어로만 번역해서 출력하세요. 다른 설명은 쓰지 마세요."
                        ),
                        HumanMessage(content=last_ai_msg),
                    ]
                else:
                    # 일반 질문은 이전 답변의 숫자/문맥 오염을 막기 위해 단독 질문으로 전달
                    messages = [
                        SystemMessage(
                            content="당신은 한국어와 영어를 모두 이해하는 친절한 AI 비서입니다. 질문에 간결하고 정확하게 답변하세요."
                        ),
                        HumanMessage(content=user_input),
                    ]

                chain = llm | StrOutputParser()
                answer = chain.stream(messages)

                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))

                add_history("assistant", "".join(chunks))


if __name__ == "__main__":
    main()
