from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
#from langchain_community.vectorstores import Chroma
import config
import os
from google.cloud import storage
from langchain_openai import ChatOpenAI
import logging
import json
import streamlit as st
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from openai import OpenAI
import PyPDF2
from dotenv import load_dotenv
load_dotenv()

# Initialize the Google Cloud Storage client
def init_gcs_client():
    client = storage.Client()
    bucket_name = config.chat_history_bucket_name  # Replace with your bucket name
    return client.bucket(bucket_name)

def load_local_prompts():
    """Load the local prompts.json file."""
    try:
        local_prompt_path = config.local_prompt_path  # Define the local path
        if os.path.exists(local_prompt_path):
            with open(local_prompt_path, "r") as f:
                prompts = json.load(f)
                logging.info("Local prompt received from the system")
                return prompts
        else:
            raise FileNotFoundError(f"Local prompts file not found: {local_prompt_path}")
    except Exception as e:
        logging.error(f"Error loading local prompts: {e}", exc_info=True)
        raise

def load_gcs_prompts():
    """Fetch prompts.json from Google Cloud Storage."""
    try:
        bucket = init_gcs_client()
        blob = bucket.blob(config.cloud_prompt_directory)
        if blob.exists():
            prompts_json = blob.download_as_text()
            logging.info("Loaded Cloud prompt at GCS")
            return json.loads(prompts_json)
        else:
            raise FileNotFoundError(f"Prompts file not found in GCS: {config.cloud_prompt_directory}")
    except Exception as e:
        logging.error(f"Error loading prompts from GCS: {e}", exc_info=True)
        raise

def fetch_prompts():
    """Fetch prompts from either GCS or local based on the flag."""
    if config.prompt_local_flag:
        logging.info("Shifting to local prompt")
        return load_local_prompts()
    else:
        logging.info("Shifting to cloud prompt")
        return load_gcs_prompts()

@st.cache_resource
def load_vectorstore():
    try:
        logging.info("Loading vectorstore with OpenAI embeddings.")
        embeddings = OpenAIEmbeddings(model=config.openai_embeddings_model_name)
        vectorstore = Chroma(persist_directory=config.output_directory,
                             embedding_function=embeddings)

        metadata = vectorstore.get()['metadatas']
        logging.info("Vectorstore loaded successfully.")
        return vectorstore, metadata
    except Exception as e:
        logging.error(f"Error loading vectorstore: {e}", exc_info=True)
        raise

def load_vectorstore_FAISS():
    try:
        logging.info("Loading FAISS vectorstore with OpenAI embeddings.")
        embeddings = OpenAIEmbeddings(model=config.openai_embeddings_model_name)
        vectorstore = FAISS.load_local(config.output_directory, embeddings,allow_dangerous_deserialization=True)
        # For FAISS, there’s no .get(), but you can retrieve metadata using a search
        # We'll just return the vectorstore and None for metadata here
        logging.info("FAISS vectorstore loaded successfully.")
        return vectorstore, None
    except Exception as e:
        logging.error(f"Error loading FAISS vectorstore: {e}", exc_info=True)
        raise

@st.cache_resource
def load_llm():
    try:
        logging.info("Loading ChatOpenAI with model and API key.")
        llm = ChatOpenAI(temperature=0.0, 
                         model=config.openai_model_name,
                         openai_api_key=config.OPENAI_API_KEY)
        logging.info("LLM loaded successfully.")
        return llm
    except Exception as e:
        logging.error(f"Error loading LLM: {e}", exc_info=True)
        raise

@st.cache_resource
def load_stream_llm():
    try:
        logging.info("Loading OpenAI client for streaming.")
        client = OpenAI()
        logging.info("OpenAI client loaded successfully.")
        return client
    except Exception as e:
        logging.error(f"Error loading OpenAI client: {e}", exc_info=True)
        raise

def get_vectorstore_context(input, vectorstore, K):
    try:
        logging.info(f"Fetching vectorstore context for input: {input}")
        result = vectorstore.max_marginal_relevance_search(input, k=K, filter={})
        logging.info(f"Vectorstore context fetched successfully.")
        return result
    except Exception as e:
        logging.error(f"Error fetching vectorstore context: {e}", exc_info=True)
        raise

def get_vectorstore_context_with_sqr(input, vectorstore, K, filtered_index=[]):
    try:
        logging.info(f"Fetching vectorstore context with filtered indices: {filtered_index}")
        if len(filtered_index) > 0:
            filter_vectorstore = [{"idx": val} for val in filtered_index]
            filter_vectorstore = {"$or": filter_vectorstore}
        else:
            filter_vectorstore = {}

        result = vectorstore.max_marginal_relevance_search(input, k=K, filter={})
        logging.info("Vectorstore context fetched with SQR successfully.")
        return result
    except Exception as e:
        logging.error(f"Error fetching vectorstore context with SQR: {e}", exc_info=True)
        raise

def generate_metadata_from_document(client, metadata_prompt, transcript):
    try:
        logging.info(f"Generating metadata from document with given transcript.")
        conversation_history = [SystemMessage(content=metadata_prompt)]
        conversation_history.append(HumanMessage(content=str(transcript)))
        stream = client.chat.completions.create(
                    model=config.openai_model_name,
                    messages=[{"role": "system" if isinstance(m, SystemMessage) else 
                               "assistant" if isinstance(m, AIMessage) else 
                               "user" if isinstance(m, HumanMessage) else "unknown",
                               "content": m.content}
                               for m in conversation_history],
                    stream=True)
        response = st.write_stream(stream)
        logging.info("Metadata generation completed successfully.")
        return response
    except Exception as e:
        logging.error(f"Error generating metadata: {e}", exc_info=True)
        raise

def generate_chat_title(first_question, llm, prompts):
    try:
        logging.info(f"Generating chat title for the first question: {first_question}")
        conversation_history = [SystemMessage(content=prompts["title_prompt"])]
        conversation_history.append(HumanMessage(content=str(first_question)))
        response = llm(conversation_history).content.strip()
        logging.info(f"Chat title generated successfully: {response}")
        return response
    except Exception as e:
        logging.error(f"Error generating chat title: {e}", exc_info=True)
        raise

def should_recommend(query, llm, prompts):
    try:
        logging.info(f"Classifying if a recommendation should be made for the query: {query}")
        conversation_history = [SystemMessage(content=prompts["classification_prompt"])]
        conversation_history.append(HumanMessage(content=str(query)))
        response = llm(conversation_history).content.strip()
        logging.info(f"Recommendation classification result: {response}")
        return response
    except Exception as e:
        logging.error(f"Error during recommendation classification: {e}", exc_info=True)
        raise


def simple_gpt_case_recommendation(question, client, prompts):
    try:
        logging.info(f"Generating simple GPT case recommendation for question: {question}")
        conversation_history = [SystemMessage(content=prompts["similar_cases_prompt"])]
        conversation_history.append(HumanMessage(content=str(question)))
        stream = client.chat.completions.create(
                    model=config.openai_model_name,
                    messages=[{"role": "system" if isinstance(m, SystemMessage) else 
                               "assistant" if isinstance(m, AIMessage) else 
                               "user" if isinstance(m, HumanMessage) else "unknown",
                               "content": m.content}
                               for m in conversation_history],
                    stream=True)
        response = st.write_stream(stream)
        logging.info("Simple GPT case recommendation generated successfully.")
        return response
    except Exception as e:
        logging.error(f"Error generating case recommendation: {e}", exc_info=True)
        raise

def prompt_generator(additional_feedback, llm, feedback_prompt):
    conversation_history = [SystemMessage(content=feedback_prompt)]
    conversation_history.append(HumanMessage(content=str(additional_feedback)))
    response = llm(conversation_history).content.strip()
    return response

def update_conversation_memory(history, query, response):
    """
    Update the query and response to the conversational history
    Params:
        history: copy of streamlit.session.conversational_history
        query: query asked by the user
        response: response generated by LLM for the query
    """
    try:
        logging.info("Updating conversation memory with the new query and response.")
        history.append(HumanMessage(content=query))
        history.append(AIMessage(content=response))

        if len(history) > 2 * (config.conversation_memory_limit + 1):
            history = history[0:1] + history[3:]

        logging.info("Conversation memory updated successfully.")
        return history
    except Exception as e:
        logging.error(f"Error updating conversation memory: {e}", exc_info=True)
        raise

# Function to chunk PDF documents
def chunk_pdf_documents(pdf_file):
    text_chunks = []
    metadata_list = []
    reader = PyPDF2.PdfReader(pdf_file)

    for page_number in range(len(reader.pages)):
        page = reader.pages[page_number]
        page_text = page.extract_text()

        text_chunks.append(page_text)
        metadata_list.append({
            'page_number': page_number,
            'document_name': pdf_file.name,
            'folder': 'Uploaded PDFs',
        })

    return text_chunks, metadata_list