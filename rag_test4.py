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
from langchain_core.runnables import RunnablePassthrough
from langserve import RemoteRunnable

def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)

def get_text(docs):
    
    doc_list = []
    
    for doc in docs:
        file_name = doc.name # doc 객체의 이름을 파일 이름으로 사용
        with open(file_name, "wb") as file: # 파일을 doc.name으로 저장
            file.write(doc.getvalue())
            logger.info(f"Upload {file_name}")
        if '.pdf' in doc.name:
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif '.docx' in doc.name:
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        elif '.pptx' in doc.name:
            loader = UnstructuredPowerPointLoader(file_name)
            documents = loader.load_and_split()
            
        doc_list.extend(documents)
    return doc_list

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len
    )
    chunks = text_splitter.split_documents(text)
    return chunks

def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
        )
    vectordb = FAISS.from_documents(text_chunks, embeddings)
    
    return vectordb

def main():
    
    global retriever
    
    st.set_page_config(
    page_title="Streamlit_remote_RAG",
    page_icon=":books:")
    
    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")
    
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
       
    #채팅 대화기록을 점검
    if "store" not in st.session_state:
        st.session_state["store"] =dict()
     
        
    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)
            
    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))
     
    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None
        
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
        
    with st.sidebar:
        uploaded_files = st.file_uploader("Upload your file",type=['pdf','docx','pptx'],accept_multiple_files = True)
        process = st.button("Process")
    
    if process:
        
        files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(files_text)
        vectorstore = get_vectorstore(text_chunks)
        retriever = vectorstore.as_retriever(search_type = 'mmr', vervose = True)
        st.session_state['retriever']=retriever
        
        st.session_state.processComplete = True
        
    if 'messages' not in st.session_state:
        st.session_state['messages'] = [{"role": "assistant",
                                         "content": "안녕하세요! 주어진 문서에 대해 궁금하신 것이 있으면 언제든 물어봐주세요!"}]
    
    def format_docs(docs):
    # 검색한 문서 결과를 하나의 문단으로 햡쳐줍니다.
        return "\n\n".join(doc.page_content for doc in docs)
    
    RAG_PROMPT_TEMPLATE = """
            당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI입니다.
            검색된 문맥을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
            답을 모른다면 모른다고 답변하세요.

            Question: {question}
            Context: {context}
            History: {history}
            Answer:"""
                        
    print_history()
    
    if user_input := st.chat_input("메세지를 입력해 주세요."):
        #사용자가 입력한 내용
        add_history("user", user_input)
        st.chat_message("user").write(f"{user_input}")
        with st.chat_message("assistant"):
            
            llm = RemoteRunnable("https://unimpeded-stark-subpanel.ngrok-free.dev/llm/")
            chat_container = st.empty()
            
            if st.session_state.processComplete==True:
                prompt1 = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
                
                retriever = st.session_state['retriever']
                # 체인을 생성합니다.
                rag_chain = (
                    {
                        "context": retriever | format_docs,
                        "question": RunnablePassthrough(),
                        "history": lambda x: history_text,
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
                # 현재 질문을 제외한 이전 대화 기록 가져오기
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
                "없음",
            )
                
                prompt2 = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "당신은 한국어와 영어를 모두 이해하는 친절한 AI 비서입니다. "
                    "사용자의 질문에 직접 답변하세요. "
                    "번역을 요청하면 반드시 [직전 AI 답변]에 적힌 문장만 번역하고, "
                    "다른 이전 답변이나 사용자 질문은 절대 번역하지 마세요. "
                    "프롬프트의 지시문을 답변으로 출력하지 마세요.",
                ),
                (
                    "human",
                    "[직전 AI 답변]\n{last_ai_msg}\n\n"
                    "[이전 대화 기록]\n{history}\n\n"
                    "[현재 사용자 질문]\n{input}",
                ),
            ])

            chain = prompt2 | llm | StrOutputParser()

            answer = chain.stream({
                "last_ai_msg": last_ai_msg,
                "history": history_text,
                "input": user_input,
            })

            chunks = []

            for chunk in answer:
                chunks.append(chunk)
                chat_container.markdown("".join(chunks))

            add_history("assistant", "".join(chunks))

        
if __name__ == '__main__':
    main()
