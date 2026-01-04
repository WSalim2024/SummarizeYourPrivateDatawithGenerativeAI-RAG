import os
import torch
import logging
import traceback

print("--- LOADING WORKER.PY (LOCAL MODEL VERSION) ---")

# --- DISABLE TELEMETRY ---
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain.chains import ConversationalRetrievalChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for GPU
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Global variables
conversation_chain = None
chat_history = []
llm_hub = None
embeddings = None


def init_llm():
    global llm_hub, embeddings

    # Model: Google Flan T5 Large
    model_name = "google/flan-t5-large"

    logger.info(f"Loading local model: {model_name}")
    logger.info(f"Using device: {DEVICE}")

    try:
        # Load tokenizer and model locally
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        # Move model to GPU if available
        if DEVICE == "cuda:0":
            model = model.to(DEVICE)
            logger.info("Model moved to GPU")

        # Create a text2text-generation pipeline
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=0.1,
            device=0 if DEVICE == "cuda:0" else -1
        )

        # Wrap the pipeline for LangChain
        llm_hub = HuggingFacePipeline(pipeline=pipe)
        logger.info("Local LLM pipeline initialized successfully")

    except Exception as e:
        logger.error(f"Failed to load local model: {e}")
        raise e

    # Initialize Embeddings
    logger.info(f"Initializing embeddings on {DEVICE}...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": DEVICE}
        )
    except Exception as e:
        logger.error(f"Failed to initialize embeddings: {e}")
        raise e

    logger.info("Initialization Complete.")

def reset_conversation():
    global chat_history, conversation_chain
    chat_history = []
    conversation_chain = None
    return True

def process_document(document_path):
    global conversation_chain

    logger.info(f"Processing document: {document_path}")

    try:
        loader = PyPDFLoader(document_path)
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
        texts = text_splitter.split_documents(documents)

        db = Chroma.from_documents(texts, embedding=embeddings)

        # Simple Prompt for T5
        template = """Answer the question based on the context below. If you don't know, search the internet for the answer".

Context:
{context}

Question:
{question}

Chat History:
{chat_history}

Answer:
"""
        QA_CHAIN_PROMPT = PromptTemplate(
            input_variables=["context", "question", "chat_history"],
            template=template
        )

        conversation_chain = ConversationalRetrievalChain.from_llm(
            llm=llm_hub,
            retriever=db.as_retriever(search_kwargs={'k': 2}),
            return_source_documents=False,
            combine_docs_chain_kwargs={"prompt": QA_CHAIN_PROMPT}
        )
        logger.info("Chain created successfully.")

    except Exception as e:
        logger.error(f"Error processing document: {e}")
        traceback.print_exc()


def process_prompt(prompt):
    global conversation_chain
    global chat_history

    if conversation_chain is None:
        return "Please upload a document first."

    try:
        output = conversation_chain.invoke({
            "question": prompt,
            "chat_history": chat_history
        })

        answer = output.get("answer", "")

        if "Answer:" in answer:
            answer = answer.split("Answer:")[-1].strip()

        chat_history.append((prompt, answer))
        return answer

    except Exception as e:
        logger.error(f"Error processing prompt: {e}")
        traceback.print_exc()
        return "I'm sorry, I encountered an error. Please try re-uploading the document."


# Auto-initialize on import
init_llm()