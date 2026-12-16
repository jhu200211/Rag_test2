
import os
import tempfile
import streamlit as st
import tiktoken

from operator import itemgetter
from loguru import logger

from langchain_core.messages import (
    AIMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
)

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langserve import RemoteRunnable


# ==========================================
# 1. Token 계산
# ==========================================

def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


# ==========================================
# 2. 파일에서 텍스트 추출
# ==========================================

def get_text(docs):
    doc_list = []

    for doc in docs:
        suffix = os.path.splitext(doc.name)[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as file:
            file.write(doc.getvalue())
            file_name = file.name

        try:
            logger.info(f"Upload {doc.name}")

            if suffix == ".pdf":
                loader = PyPDFLoader(file_name)

            elif suffix == ".docx":
                loader = Docx2txtLoader(file_name)

            elif suffix == ".pptx":
                loader = UnstructuredPowerPointLoader(file_name)

            else:
                continue

            documents = loader.load()
            doc_list.extend(documents)

        finally:
            if os.path.exists(file_name):
                os.remove(file_name)

    return doc_list


# ==========================================
# 3. 텍스트 청크 분할
# ==========================================

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )

    chunks = text_splitter.split_documents(text)

    return chunks


# ==========================================
# 4. 벡터 저장소 생성
# ==========================================

def get_vectorstore(text_chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectordb = FAISS.from_documents(
        text_chunks,
        embeddings
    )

    return vectordb


# ==========================================
# 5. 문서 내용 합치기
# ==========================================

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# ==========================================
# 6. 이전 대화 내용 가져오기
# ==========================================

def get_previous_exchange(messages):

    previous_messages = messages[:-1]

    last_ai_msg = None
    last_user_msg = None

    # 가장 최근 AI 답변 찾기
    for i in range(len(previous_messages) - 1, -1, -1):

        if previous_messages[i].role == "assistant":

            last_ai_msg = previous_messages[i].content

            # 해당 AI 답변 이전의 사용자 질문 찾기
            for j in range(i - 1, -1, -1):

                if previous_messages[j].role == "user":
                    last_user_msg = previous_messages[j].content
                    break

            break

    return last_user_msg, last_ai_msg


# ==========================================
# 7. 번역 요청 판별
# ==========================================

def is_translation_request(user_input):

    keywords = [
        "번역",
        "영어로",
        "영어로 바꿔",
        "영어로 번역",
        "영문으로",
        "translate",
        "in English",
    ]

    return any(
        keyword.lower() in user_input.lower()
        for keyword in keywords
    )


# ==========================================
# 8. 번역 프롬프트
# ==========================================

TRANSLATION_PROMPT = """
당신은 전문 번역 AI입니다.

이전 대화의 질문과 답변을 참고하여
가장 최근 AI 답변을 자연스러운 영어로 번역하세요.

규칙:
1. 번역 대상은 이전 AI의 답변입니다.
2. 이전 사용자 질문은 번역의 문맥을 파악하는 용도로 사용하세요.
3. 문맥에 맞게 자연스럽고 정확한 영어 문장으로 번역하세요.
4. 원래 답변의 의미를 유지하세요.
5. 번역 결과만 출력하세요.
6. 한국어 설명이나 추가적인 설명은 출력하지 마세요.

이전 사용자 질문:
{previous_question}

번역할 AI 답변:
{previous_answer}

영어 번역:
"""


# ==========================================
# 9. RAG 프롬프트
# ==========================================

RAG_PROMPT_TEMPLATE = """
당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI입니다.

검색된 문맥을 사용하여 질문에 맞는 답변을
30단어 이내로 하세요.

답을 모른다면 모른다고 답변하세요.

Question: {question}

Context: {context}

History: {history}

Answer:
"""


# ==========================================
# 10. 메인 함수
# ==========================================

def main():

    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon=":books:",
    )

    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    # --------------------------------------
    # 세션 초기화
    # --------------------------------------

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "store" not in st.session_state:
        st.session_state["store"] = dict()

    if "processComplete" not in st.session_state:
        st.session_state["processComplete"] = False

    if "retriever" not in st.session_state:
        st.session_state["retriever"] = None

    # --------------------------------------
    # 대화 출력
    # --------------------------------------

    def print_history():

        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    # --------------------------------------
    # 대화 저장
    # --------------------------------------

    def add_history(role, content):

        st.session_state.messages.append(
            ChatMessage(
                role=role,
                content=content
            )
        )

    # ======================================
    # 사이드바
    # ======================================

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

    # ======================================
    # 문서 처리
    # ======================================

    if process:

        if uploaded_files:

            with st.spinner("문서를 처리하고 있습니다..."):

                files_text = get_text(uploaded_files)

                text_chunks = get_text_chunks(files_text)

                if text_chunks:

                    vectorstore = get_vectorstore(text_chunks)

                    retriever = vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": 4,
                            "fetch_k": 10,
                        }
                    )

                    st.session_state["retriever"] = retriever

                    st.session_state.processComplete = True

                    st.success("문서 처리가 완료되었습니다!")

                else:
                    st.error("문서에서 텍스트를 추출하지 못했습니다.")

        else:
            st.warning("파일을 먼저 업로드해 주세요.")

    # ======================================
    # 기존 대화 출력
    # ======================================

    print_history()

    # ======================================
    # 사용자 질문 입력
    # ======================================

    if user_input := st.chat_input("메세지를 입력해 주세요."):

        # 사용자 질문 저장
        add_history("user", user_input)

        st.chat_message("user").write(user_input)

        # ----------------------------------
        # LLM 연결
        # ----------------------------------

        llm = RemoteRunnable(
            "https://unimpeded-stark-subpanel.ngrok-free.dev/llm/"
        )

        with st.chat_message("assistant"):

            chat_container = st.empty()

            # ----------------------------------
            # 이전 대화 가져오기
            # ----------------------------------

            previous_question, last_ai_msg = get_previous_exchange(
                st.session_state.messages
            )

            # ==================================
            # 1. 번역 요청 우선 처리
            # ==================================

            if is_translation_request(user_input) and last_ai_msg:

                translation_prompt = ChatPromptTemplate.from_template(
                    TRANSLATION_PROMPT
                )

                translation_chain = (
                    translation_prompt
                    | llm
                    | StrOutputParser()
                )

                answer = translation_chain.stream({

                    "previous_question": previous_question or "없음",

                    "previous_answer": last_ai_msg,

                })

                chunks = []

                for chunk in answer:

                    chunks.append(chunk)

                    chat_container.markdown(
                        "".join(chunks)
                    )

                add_history(
                    "assistant",
                    "".join(chunks)
                )

            # ==================================
            # 2. RAG 문서 기반 질문 처리
            # ==================================

            elif st.session_state.processComplete:

                retriever = st.session_state["retriever"]

                history_text = (
                    "\n".join(
                        f"{msg.role}: {msg.content}"
                        for msg in st.session_state.messages[:-1]
                    )
                    or "없음"
                )

                prompt1 = ChatPromptTemplate.from_template(
                    RAG_PROMPT_TEMPLATE
                )

                rag_chain = (

                    {
                        "context": (
                            itemgetter("question")
                            | retriever
                            | format_docs
                        ),

                        "question": itemgetter("question"),

                        "history": lambda _: history_text,

                    }

                    | prompt1
                    | llm
                    | StrOutputParser()

                )

                answer = rag_chain.stream({
                    "question": user_input
                })

                chunks = []

                for chunk in answer:

                    chunks.append(chunk)

                    chat_container.markdown(
                        "".join(chunks)
                    )

                add_history(
                    "assistant",
                    "".join(chunks)
                )

            # ==================================
            # 3. 일반 대화 처리
            # ==================================

            else:

                messages = [

                    SystemMessage(
                        content="""
                        당신은 한국어와 영어를 모두 이해하는
                        친절한 AI 비서입니다.

                        질문에 간결하고 정확하게 답변하세요.
                        이전 대화의 문맥이 필요한 질문은
                        대화 기록을 참고하세요.
                        """
                    ),

                ]

                # 이전 대화 문맥 추가
                for msg in st.session_state.messages[:-1]:

                    if msg.role == "user":

                        messages.append(
                            HumanMessage(
                                content=msg.content
                            )
                        )

                    elif msg.role == "assistant":

                        messages.append(
                            AIMessage(
                                content=msg.content
                            )
                        )

                # 현재 질문 추가
                messages.append(
                    HumanMessage(
                        content=user_input
                    )
                )

                chain = llm | StrOutputParser()

                answer = chain.stream(messages)

                chunks = []

                for chunk in answer:

                    chunks.append(chunk)

                    chat_container.markdown(
                        "".join(chunks)
                    )

                add_history(
                    "assistant",
                    "".join(chunks)
                )


# ==========================================
# 프로그램 실행
# ==========================================

if __name__ == "__main__":
    main()
