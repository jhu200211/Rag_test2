from operator import itemgetter
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import ChatMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredPowerPointLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langserve import RemoteRunnable

NGROK_LLM_URL = "https://unimpeded-stark-subpanel.ngrok-free.dev/llm/"

RAG_PROMPT_TEMPLATE = """당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI입니다.
제공된 '검색된 문맥'에 없는 사실(주소, 숫자, 고유 정보 등)은 추측하거나 지어내지 말고 모른다고 답하세요.

이전 대화:
{history}

검색된 문맥:
{context}

사용자 질문:
{question}

이전 대화의 맥락을 참고하여 간결하고 정확하게 답변하세요.
번역 요청이라면 직전 AI의 답변을 정확하게 번역하세요.

Answer:"""

CHAT_PROMPT_TEMPLATE = """당신은 친절한 AI 비서입니다.
사실이 불확실하거나 모르는 내용은 지어내지 말고 솔직하게 모른다고 답하세요.

이전 대화 기록:
{history}

현재 사용자 질문:
{input}

이전 대화의 맥락을 참고하여 간결하고 정확하게 답변하세요.
번역 요청이라면 직전 AI의 답변을 정확하게 번역하세요.

Answer:"""


def tiktoken_len(text: str) -> int:
    tokenizer = tiktoken.get_encoding("cl100k_base")
    return len(tokenizer.encode(text))


def get_text(docs):
    doc_list = []
    for doc in docs:
        file_name = doc.name
        with open(file_name, "wb") as file:
            file.write(doc.getvalue())
            logger.info(f"Upload {file_name}")

        lower_name = file_name.lower()
        if lower_name.endswith(".pdf"):
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif lower_name.endswith(".docx"):
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        elif lower_name.endswith(".pptx"):
            loader = UnstructuredPowerPointLoader(file_name)
            documents = loader.load_and_split()
        else:
            logger.warning(f"Unsupported file type: {file_name}")
            continue

        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    return text_splitter.split_documents(text)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(text_chunks):
    embeddings = get_embeddings()
    return FAISS.from_documents(text_chunks, embeddings)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon=":books:",
    )
    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = False

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role: str, content: str):
        st.session_state.messages.append(ChatMessage(role=role, content=content))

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

    if process:
        if not uploaded_files:
            st.warning("먼저 PDF, DOCX, PPTX 파일을 업로드해 주세요.")
        else:
            with st.spinner("문서를 처리하는 중..."):
                files_text = get_text(uploaded_files)
                text_chunks = get_text_chunks(files_text)
                vectorstore = get_vectorstore(text_chunks)
                st.session_state.retriever = vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"verbose": True},
                )
                st.session_state.processComplete = True
            st.success("문서 처리가 완료되었습니다.")

    print_history()

    if user_input := st.chat_input("메세지를 입력해 주세요."):
        add_history("user", user_input)
        st.chat_message("user").write(user_input)

        with st.chat_message("assistant"):
            llm = RemoteRunnable(NGROK_LLM_URL)
            chat_container = st.empty()

            # 방금 추가한 현재 user 메시지를 제외한 이전 대화 기록만 구성
            history_text = "\n".join(
                f"{msg.role}: {msg.content}"
                for msg in st.session_state.messages[:-1]
            ) or "없음"

            if st.session_state.processComplete and st.session_state.retriever is not None:
                prompt1 = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
                retriever = st.session_state.retriever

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
                stream_iter = rag_chain.stream({"question": user_input})
            else:
                prompt2 = ChatPromptTemplate.from_template(CHAT_PROMPT_TEMPLATE)
                chain = prompt2 | llm | StrOutputParser()
                stream_iter = chain.stream({
                    "history": history_text,
                    "input": user_input,
                })

            chunks = []
            for chunk in stream_iter:
                chunks.append(chunk)
                chat_container.markdown("".join(chunks))

            full_response = "".join(chunks)
            add_history("assistant", full_response)


if __name__ == "__main__":
    main()
