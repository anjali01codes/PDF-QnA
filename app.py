from dotenv import load_dotenv
import os


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
load_dotenv()
from pydantic import BaseModel
from typing import Literal
import fitz
from PIL import Image
import pytesseract
from transformers import pipeline
from langchain_core.documents import Document
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
##from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore

import streamlit as st
from time import sleep

class IntentResult(BaseModel):
    intent: Literal["TRANSLATION", "DOCUMENT", "GENERAL"]


MODEL_PATH = os.getenv("QWEN_MODEL_PATH")
EMBEDDING_MODEL_PATH = os.getenv("EMBEDDING_MODEL_PATH")

@st.cache_resource
def load_qwen():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=quantization_config,
        device_map="auto"
    )

    return tokenizer, model

def ask_qwen(prompt, max_new_tokens=300):

    tokenizer, model = load_qwen()

    messages = [
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return answer


##layoutlm = pipeline(
  ##  "document-question-answering",
    ##model="impira/layoutlm-document-qa"
##*/)

if "vector_db" not in st.session_state:
    st.session_state.vector_db=None

if "messages" not in st.session_state:
    st.session_state.messages=[]


def page_needs_ocr(text):
    return len(text.strip()) < 30


def extract_scanned_page(page):
    pix = page.get_pixmap(dpi=200)

    img = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    text = pytesseract.image_to_string(img)

    return text


def document_process(path):

    ##1.Doc Loading
    loader= PyPDFLoader(path)
    docs=loader.load()

    pdf=fitz.open(path)

    final_docs=[]

    for i, page in enumerate(pdf):

        text = docs[i].page_content

        if page_needs_ocr(text):

            text = extract_scanned_page(page)

        final_docs.append(
            Document(
                page_content=text,
                metadata={"page": i + 1}
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(final_docs)

    embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_PATH
)

    vector_db = InMemoryVectorStore.from_documents(
        chunks,
        embeddings
    )

    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True
#context=""

#for doc in documents:
    #context=context + doc.page_content + "\n\n"

#print("\nRetrieved Chunks")
#print("=" * 50)

#for i, doc in enumerate(documents, 1):
    #print(f"\nChunk {i}")
    #print("-" * 30)
    #print(doc.page_content)   
    # 
    #  
##function to decide the intent

def detect_intent(query):

    prompt = f"""
    Classify the user's request into exactly one of these categories:

    TRANSLATION
    DOCUMENT
    GENERAL

    TRANSLATION:
    The user wants text translated from one language to another.

    DOCUMENT:
    The user is asking something about the uploaded PDF.

    GENERAL:
    Greetings, thanks, goodbye, or normal conversation.

    User request:
    {query}

    Return only one word:
    TRANSLATION, DOCUMENT, or GENERAL
    """

    result = ask_qwen(prompt, max_new_tokens=10)

    result= result.strip().upper()
    if "TRANSLATION" in result:
        result="TRANSLATION"

    elif "DOCUMENT" in result:
        result="DOCUMENT"

    elif "GENERAL" in result:
        result="GENERAL"

    intent_result=IntentResult(intent=result)

    return intent_result.intent

st.subheader("Document Q&A Chatbot- Ask anything")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded=False


### document uploaded
if not st.session_state.document_uploaded:
    file= st.file_uploader(label="Select your PDF File", type="pdf")
    if file:
        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue())

        with st.spinner("Processing...."):
            document_process("./uploaded_document.pdf")  

        st.markdown("Document Processed Successfully...")
        sleep(2)
        st.rerun()


if st.session_state.document_uploaded and st.session_state.vector_db:
    for oneMessage in st.session_state.messages:
        role=oneMessage["role"]
        content=oneMessage["content"]

        st.chat_message(role).markdown(content)


    query=st.chat_input("Ask Anything...")
    if query:
        st.session_state.messages.append({"role":"user","content":query})
        st.chat_message("user").markdown(query)

        intent = detect_intent(query)

        if intent == "TRANSLATION":

            prompt = f"""
            Translate the following text according to the user's request.

            Preserve the original meaning.
            Do not add explanations unless necessary.

            User request:
            {query}
            """

            answer_text = ask_qwen(prompt)
            

        elif intent == "GENERAL":

            prompt = f"""
            Respond naturally and briefly to the user's message.

            User message:
            {query}
            """

            answer_text = ask_qwen(prompt)

        else:

            documents= st.session_state.vector_db.similarity_search(query,k=4)
            context = ""

            for doc in documents:
                page = doc.metadata.get("page", "Unknown")
                context += f"Page {page}:\n{doc.page_content}\n\n"

            prompt=f"""You are an intelligent and friendly Q&A assistant.

            Rules:
            1. Answer using ONLY the provided context from the uploaded document.
            2. If the answer is found, respond naturally and clearly.
            3. When possible, mention the page number where the information was found (if the context includes page metadata).
            4. If the answer is not present in the context, reply: "I couldn't find that information in the uploaded document."
            5. Do not guess, infer, or invent information beyond the provided context.

            Context:
            {context}

            Question:
            {query}
            """
            answer_text = ask_qwen(prompt)

        st.chat_message("assistant").markdown(answer_text)
        st.session_state.messages.append({
         "role": "assistant",
        "content": answer_text
        })