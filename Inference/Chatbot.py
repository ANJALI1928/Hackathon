# Importing the necessary libraries
import openai
import re
import streamlit as st
import os
from st_copy_to_clipboard import st_copy_to_clipboard
from google.cloud import storage
import logging
import io  # Added for in-memory logging
from langchain.schema import HumanMessage, SystemMessage
import ast
#import prompts
import config
from datetime import datetime
import json
import utils
# from self_query_retriever import SelfQueryRetriever
from PIL import Image
from langdetect import detect
import mtranslate
from dotenv import load_dotenv
import logging
load_dotenv()

GOOGLE_CLOUD_CREDENTIALS = config.GOOGLE_APPLICATION_CREDENTIALS
openai.api_key = config.OPENAI_API_KEY

# Initialize an in-memory log stream (for cloud logging)
log_stream = None
# Initialize current log date at the beginning of the script
current_log_date = datetime.today().strftime('%Y%m%d')


def upload_log_to_gcs(log_content):
    """Upload the new log content by appending it to the existing logs in GCS."""
    global current_log_date  # Reference the global current log date

    try:
        # Get the current date dynamically
        date_string = datetime.today().strftime('%Y%m%d')
        cloud_logger_directory = f'Daily Logs/{date_string}'

        bucket = utils.init_gcs_client()
        blob_name = f"{cloud_logger_directory}/InferenceLogFile.txt"
        blob_name = blob_name.replace("\\", "/")  # Ensure correct path format
        blob = bucket.blob(blob_name)

        # If the current date is different from the log date, start a fresh log
        if date_string != current_log_date:
            # Start a fresh log by not appending the previous day's logs
            combined_log_content = log_content
            current_log_date = date_string  # Update the current log date
        else:
            # If it's the same day, append to the existing log
            if blob.exists():
                # Fetch existing logs and append the new content
                existing_log = blob.download_as_text()
                combined_log_content = existing_log + log_content
            else:
                # Start a new log if it doesn't exist
                combined_log_content = log_content

        # Upload the combined logs to GCS
        blob.upload_from_string(combined_log_content)
        logging.info(f"Log content successfully uploaded to Google Cloud Storage at {blob_name}.")
    
    except Exception as e:
        logging.error(f"Error uploading log content to Google Cloud Storage: {e}")


def init_logger(local_flag):
    try:
        # Remove all handlers associated with the root logger to avoid duplicate logging
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)

        # Get the current date dynamically
        date_string = datetime.today().strftime('%Y%m%d')
        
        if local_flag:
            # Dynamically create the local logger directory for each day
            logger_directory = f"../../8_Logs/{date_string}/"

            # Ensure the local logger directory exists
            if not os.path.exists(logger_directory):
                os.makedirs(logger_directory)

            # Set up logging to write to a file
            log_file = os.path.join(logger_directory, "InferenceLogFile.txt")

            # Check if the log file already exists and create it if not
            if not os.path.exists(log_file):
                open(log_file, 'w').close()

            # Configure logging to write to the file
            logging.basicConfig(
                filename=log_file,
                filemode='a',  # Append mode
                format='%(asctime)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S',
                level=logging.INFO
            )
            for handler in logging.root.handlers:
                if isinstance(handler, logging.FileHandler):
                    handler.flush()
            logging.info("Local logger initialized successfully.")
            logging.info(f"Local logging set up at: {log_file}")

        else:
            # Dynamically set cloud logger directory
            cloud_logger_directory = f'Daily Logs/{date_string}'
            
            # Set up logging to write to an in-memory stream for cloud logging
            global log_stream
            log_stream = io.StringIO()
            logging.basicConfig(
                stream=log_stream,
                format='%(asctime)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S',
                level=logging.INFO
            )
            logging.info("Cloud logger initialized successfully.")
            logging.info(f"Cloud logging set up with in-memory logging at {cloud_logger_directory}.")

    except Exception as e:
        print(f"Error initializing logger: {e}")
        raise

def download_existing_log_from_gcs():
    """Download the existing log from GCS if it exists, and return its content."""
    try:
        bucket = utils.init_gcs_client()
        blob_name = f"{config.cloud_logger_directory}/InferenceLogFile.txt"
        blob = bucket.blob(blob_name)

        if blob.exists():
            existing_log = blob.download_as_text()
            logging.info(f"Existing log found: {blob_name}")
            return existing_log
        else:
            logging.info(f"No existing log found: {blob_name}")
            return ""  # Return empty string if no log exists
    except Exception as e:
        logging.error(f"Error downloading log content from GCS: {e}")
        return ""  # Return empty string in case of error
    
# Function to load chat history from Google Cloud Storage
def load_chat_history_from_gcs():
    try:
        logging.info("Starting to load chat history from Google Cloud Storage.")
        bucket = utils.init_gcs_client()
        blob = bucket.blob(config.chat_history_json_file)
        if blob.exists():
            content = blob.download_as_text()
            logging.info("Chat history successfully loaded from cloud.")
            return json.loads(content)
        else:
            logging.warning("No chat history found in Google Cloud Storage.")
            return []  # Return empty list if no file exists
    except Exception as e:
        logging.error(f"Error loading chat history from cloud: {e}", exc_info=True)  # exc_info=True logs the traceback
        st.error(f"Error loading chat history from cloud: {e}")
        return []

# Function to save chat history to Google Cloud Storage
def save_chat_history_to_gcs(chat_history):
    try:
        logging.info("Starting to save chat history to Google Cloud Storage.")
        bucket = utils.init_gcs_client()
        blob = bucket.blob(config.chat_history_json_file)
        blob.upload_from_string(json.dumps(chat_history, indent=4))
        logging.info("Chat history successfully saved to cloud.")
    except Exception as e:
        logging.error(f"Error saving chat history to cloud: {e}", exc_info=True)
        st.error(f"Error saving chat history to cloud: {e}")

# Function to load chat history from local storage
def load_chat_history_from_local():
    try:
        logging.info("Starting to load chat history from local storage.")
        if os.path.exists(config.chat_history_json_file):
            with open(config.chat_history_json_file, "r") as f:
                logging.info("Chat history successfully loaded from local storage.")
                return json.load(f)
        else:
            logging.warning("No chat history found in local storage.")
            return []  # Return empty list if no file exists
    except json.JSONDecodeError as e:
        logging.error(f"Error decoding chat history JSON from local storage: {e}", exc_info=True)
        return []
    except Exception as e:
        logging.error(f"Unexpected error loading chat history from local storage: {e}", exc_info=True)
        return []

# Function to save chat history to local storage
def save_chat_history_to_local(chat_history):
    try:
        logging.info("Starting to save chat history to local storage.")
        with open(config.chat_history_json_file, "w") as f:
            json.dump(chat_history, f, indent=4)
        logging.info("Chat history successfully saved to local storage.")
    except Exception as e:
        logging.error(f"Error saving chat history to local storage: {e}", exc_info=True)

# General functions to load and save chat history based on the local_flag
def load_chat_history(local_flag):
    try:
        logging.info(f"Loading chat history. Local flag is set to: {local_flag}")
        if local_flag:
            st.session_state.chat_history = load_chat_history_from_local()
            logging.info("Chat history loaded from local storage.")
        else:
            st.session_state.chat_history = load_chat_history_from_gcs()
            logging.info("Chat history loaded from Google Cloud Storage.")
    except Exception as e:
        logging.error(f"Error loading chat history: {e}", exc_info=True)

def save_chat_history(local_flag):
    try:
        logging.info(f"Saving chat history. Local flag is set to: {local_flag}")
        
        # Handle local and cloud-based storage for chat history
        if local_flag:
            save_chat_history_to_local(st.session_state.chat_history)
            logging.info("Chat history saved to local storage.")
        else:
            save_chat_history_to_gcs(st.session_state.chat_history)
            logging.info("Chat history saved to Google Cloud Storage.")

            # After saving, upload logs based on local_flag
            global log_stream
            log_content = log_stream.getvalue()  # Get the log content from in-memory log stream

            # Append new logs to existing ones and upload to GCS
            upload_log_to_gcs(log_content)

            # **Reset the in-memory log stream immediately after uploading**
            log_stream.truncate(0)
            log_stream.seek(0)
            logging.info("Logs uploaded to Google Cloud Storage and in-memory log stream cleared.")

    except Exception as e:
        logging.error(f"Error saving chat history: {e}", exc_info=True)

# Delete chat history entry by index
def delete_chat_history(index, local_flag):
    try:
        logging.info(f"Attempting to delete chat history at index: {index}")
        del st.session_state.chat_history[index]
        
        # Adjust the current chat index if necessary
        if st.session_state.current_chat_index is not None:
            if index == st.session_state.current_chat_index:
                st.session_state.current_chat_index = None
                st.session_state.messages = []  # Clear messages
                st.session_state.reset = True  # Set reset to True after deletion
                logging.info("Deleted active chat. Resetting session state.")
            elif index < st.session_state.current_chat_index:
                st.session_state.current_chat_index -= 1
                logging.info(f"Updated current chat index to {st.session_state.current_chat_index} after deletion.")
        
        save_chat_history(local_flag)
        logging.info(f"Chat history successfully deleted at index {index} and saved.")
        st.rerun()
    except Exception as e:
        logging.error(f"Error deleting chat history at index {index}: {e}", exc_info=True)

# Move chat to the top of the list
def move_chat_to_top(index, local_flag):
    try:
        logging.info(f"Moving chat at index {index} to the top of the list.")
        chat = st.session_state.chat_history.pop(index)
        st.session_state.chat_history.insert(0, chat)
        save_chat_history(local_flag)
        logging.info(f"Chat successfully moved to the top of the list and chat history saved.")
    except Exception as e:
        logging.error(f"Error moving chat at index {index} to the top: {e}", exc_info=True)

# Edit chat title
def edit_chat_title(index, new_title, local_flag):
    try:
        logging.info(f"Editing chat title at index {index} with new title: {new_title}")
        st.session_state.chat_history[index]["title"] = new_title
        save_chat_history(local_flag)
        logging.info(f"Chat title successfully edited at index {index}. New title: {new_title}")
        st.session_state.edit_index = None
        st.rerun()
    except Exception as e:
        logging.error(f"Error editing chat title at index {index}: {e}", exc_info=True)

# Main function for initialization
def init(local_flag):
    try:
        # Initialize logging based on the flag
        init_logger(local_flag)
        logging.info("Logging successfully initialized.")
    except Exception as e:
        logging.error(f"Error during system initialization: {e}", exc_info=True)
        raise

def define_system_prompt(role, scenario, task):
    system_prompt = f"Role: {role} \n\n \
                    Scenario to ensure while answering question: {scenario} \n\n \
                    Task: {task}"
    return system_prompt

def seperate_scenario_query(query, llm, prompts):
    conversation_history = [SystemMessage(content=prompts["scenario_extraction_prompt"])]
    conversation_history.append(HumanMessage(content=f"Question: {query}"))

    response = llm(conversation_history).content
    try:
        response = ast.literal_eval(response)
        return response['scenario'], response['question']
    except:
        return 'none', query

def update_query_based_on_memory(query, previous_queries, llm, prompts):
    conversation_history = [SystemMessage(content=prompts["query_updation_prompt"])]
    conversation_history.append(HumanMessage(content=f"Preceding Queries: {previous_queries} \n Current Query: {query}"))

    response = llm(conversation_history).content
    return response

def update_system_prompt(user_context, user_query, history, prompts):
    if user_context.lower() == 'none':
        return history

    system_prompt = define_system_prompt(role=prompts["role_define_system_prompt"],
                                         scenario=user_context,
                                         task=prompts["task_define_system_prompt"])
    st.session_state.system_prompt_context = user_context
    history = [SystemMessage(content=system_prompt)] + history[1:]

    return history

def update_user_query_for_similarity_search(query):
    query = f"{st.session_state.system_prompt_context} \n\n {query}"
    return query

def clear_query():
    st.session_state.input = ''
    st.session_state.query = st.session_state.input
    st.session_state.reset = False
    st.session_state.show_intermediary_text = False

def update_streamlit_sessions(session_state, system_prompt, prompts):
    if 'login_token' not in session_state:
        session_state.login_token = True
    if 'responses' not in session_state:
        session_state['responses'] = []
    if 'requests' not in session_state:
        session_state['requests'] = []
    if 'query' not in session_state:
        session_state.query = ""
    if 'conversation_history' not in session_state:
        session_state.conversation_history = [SystemMessage(content=system_prompt)]
    if 'system_prompt_context' not in session_state:
        session_state.system_prompt_context = prompts["senario_define_system_prompt"]
    if 'show_intermediary_text' not in session_state:
        session_state.show_intermediary_text = True
    if 'button_list' not in session_state:
        session_state.button_list = [False] * 4
    if 'reset' not in st.session_state:
        st.session_state.reset = True
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_history" not in st.session_state:
        load_chat_history(config.local_Flag)
    if "current_chat_index" not in st.session_state:
        st.session_state.current_chat_index = None
    if "edit_index" not in st.session_state:
        st.session_state.edit_index = None

    return session_state

def btn_b_callback_1():
    st.session_state.reset = False
    st.session_state.show_intermediary_text = False
    st.session_state.button_list[0] = True

def btn_b_callback_2():
    st.session_state.reset = False
    st.session_state.show_intermediary_text = False
    st.session_state.button_list[1] = True

def btn_b_callback_3():
    st.session_state.reset = False
    st.session_state.show_intermediary_text = False
    st.session_state.button_list[2] = True

def btn_b_callback_4():
    st.session_state.reset = False
    st.session_state.show_intermediary_text = False
    st.session_state.button_list[3] = True

def stream_response(query, vectorstore, client, llm, prompts):
    
    try: 
        logging.info(f"Processing stream response for query: {query}")
        query_lang = detect(query)
        logging.info(f"Detected language of query: {query_lang}")
        # If the query is not in English, translate it to English

        if query_lang != "en":
            query = mtranslate.translate(to_translate=query, to_language="en")
            logging.info(f"Translated query to English: {query}")
        
        previous_queries = [query for query in st.session_state.conversation_history[1::2]]
        updated_user_query = update_query_based_on_memory(query, previous_queries, llm, prompts)
        logging.info(f"Updated user query based on memory: {updated_user_query}")

        similar_context = utils.get_vectorstore_context(updated_user_query, vectorstore, K=config.retrieved_context_count)
        logging.info(f"Retrieved similar context for query: {similar_context}")

        temp_conversation_history = st.session_state.conversation_history + [
            HumanMessage(content=f"Context:\n{similar_context} \n\n Question:\n{updated_user_query}")
        ]
        logging.info(f"Updated conversation history for streaming response.")

        conv_history = [{'role': 'system', 'content': temp_conversation_history[0].content}]
        for idx, hist in enumerate(temp_conversation_history[1:]):
            if idx % 2 == 1:
                s = {'role': 'user', 'content': hist.content}
            else:
                s = {'role': 'assistant', 'content': hist.content}
            conv_history.append(s)

        stream = client.chat.completions.create(
            model=config.openai_model_name,
            messages=[{"role": m["role"], "content": m["content"]} for m in conv_history],
            stream=True,
        )
        response = st.write_stream(stream)
        logging.info("Successfully streamed first response.")

        # Ensure the yes_no_classification and similar cases are processed in English
        yes_no_classification = utils.should_recommend(query, llm, prompts).lower()
        case_recommendation_text = ''
        if yes_no_classification == 'yes':
            logging.info("Recommendation triggered for similar cases.")
            case_recommendations = utils.simple_gpt_case_recommendation(query, client, prompts)
            if case_recommendations.strip():
                case_recommendation_text = f"\n\n#### Similar Cases:\n{case_recommendations}"
        else:
            case_recommendations = " "

        logging.info(f"Case recommendations: {case_recommendations}")
        # Append the case recommendations to the response
        combined_response = response + case_recommendation_text
        logging.info(f"Final combined response: {combined_response}")

        # If the original query was not in English, translate the final response back to the original language
        if query_lang != "en":
            combined_response = mtranslate.translate(to_translate=combined_response, to_language=query_lang)
            logging.info(f"Translated combined response back to original language: {query_lang}")

        # Update conversation history with the response
        st.session_state.conversation_history = utils.update_conversation_memory(st.session_state.conversation_history, query, combined_response)
        logging.info("Conversation history successfully updated.")

        return combined_response
    
    except Exception as e:
        logging.error(f"Error during streaming response: {e}", exc_info=True)
        st.error(f"An error occurred while processing your query: {e}")
        return "An error occurred while processing your request."

def new_chat_reset():
    st.session_state.messages = []
    st.session_state.question_asked = False
    st.session_state.current_chat_index = None
    st.session_state.reset = True
    st.session_state.show_intermediary_text = True

# Update: Function to handle button query and flagging it as button-triggered
def handle_button_query(query, button_flag, vectorstore, client, llm, local_flag, prompts):
    st.session_state.show_intermediary_text = False
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user", avatar="static/human.png"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="static/bot.png"):
        response = stream_response(query, vectorstore, client, llm, prompts)

    st.session_state.messages.append({"role": "assistant", "content": response})

    # Save the chat if it's a new one or update the existing chat
    if st.session_state.current_chat_index is not None:
        # Update existing chat with button flag
        st.session_state.chat_history[st.session_state.current_chat_index]["messages"] = st.session_state.messages
        st.session_state.chat_history[st.session_state.current_chat_index]["button_triggered"] = button_flag
        move_chat_to_top(st.session_state.current_chat_index, config.local_Flag)
    else:
        # If it's a new chat, save it in the chat history
        new_chat = {
            "title": utils.generate_chat_title(query, llm, prompts),
            "messages": st.session_state.messages,
            "button_triggered": button_flag  # Add the button_triggered flag
        }
        st.session_state.chat_history.insert(0, new_chat)  # Add new chat to the top
        st.session_state.current_chat_index = 0
        save_chat_history(local_flag)

    # Reset button list after processing the query
    st.session_state.button_list = [False] * 4
    st.rerun()  # Force a refresh after button-triggered event

# Clear all chat titles and messages by emptying chat history
def clear_all_chat_titles(local_flag):
    logging.info("Clearing all chat history.")
    
    # Clear the entire chat history
    st.session_state.chat_history = []
    st.session_state.messages = []  # Clear messages
    st.session_state.current_chat_index = None  # Reset current chat index
    st.session_state.reset = True  # Set reset to True to display preset buttons
    st.session_state.show_intermediary_text = True  # Reset intermediary text if needed

    # Save the cleared chat history
    save_chat_history(local_flag)
    
    # Rerun Streamlit to reflect the cleared chat history
    #st.rerun()


# Function to format chat history into the desired format for download
def format_chat_history_for_download(chat):
    formatted_chat = ""
    for message in chat["messages"]:
        if message["role"] == "user":
            formatted_chat += f"Question: {message['content']}\n"
        elif message["role"] == "assistant":
            formatted_chat += f"Answer: {message['content']}\n"
            formatted_chat += "------"*25
            formatted_chat += "\n"
    return formatted_chat

# Function to sanitize the title for use as a filename
def sanitize_filename(title):
    # Remove any characters that are not alphanumeric, spaces, underscores, or hyphens
    sanitized_title = re.sub(r'[^\w\s-]', '', title).strip().replace(' ', '_')
    return sanitized_title

def main():
    try:
        logging.info("Starting the Chatbot application.")
        # Set the flag (True to use chat history, False to bypass it)
        use_chat_history = config.Flag  # or False based on your preference

        init(config.local_Flag)

        logging.info(f"Chat history usage flag is set to: {use_chat_history}")

        im = Image.open('static/SCI_logo_small.png')
        st.set_page_config(page_title="SCI Law Chatbot", page_icon=im)
        logging.info("Streamlit page configured with title and icon.")

        # Create two columns: one for the logo and one for the title
        col1, col2 = st.columns([1, 7])

        with col1:
            st.image('static/SCI_logo.png', width=50)  # Logo on the left
            logging.info("Displayed SCI logo on the left.")

        with col2:
            st.title('Legal Conversational Chatbot')  # Title on the right
            logging.info("Displayed title for the chatbot on the right.")

        # Load vectorstore and corresponding metadata
        vectorstore, metadata = utils.load_vectorstore_FAISS()
        client = utils.load_stream_llm()
        llm = utils.load_llm()
        logging.info("Loaded vectorstore, client, and LLM models successfully.")

        prompts= utils.fetch_prompts()

        system_prompt = define_system_prompt(role=prompts["role_define_system_prompt"],
                                            scenario=prompts["senario_define_system_prompt"],
                                            task=prompts["task_define_system_prompt"])

        st.session_state = update_streamlit_sessions(st.session_state, system_prompt, prompts = prompts)
        logging.info("Updated session state with system prompt.")

        # Check flag before managing chat history
        if use_chat_history:
            logging.info("Chat history management is enabled.")
            # Save chat history if a new chat has been initiated
            if st.session_state.current_chat_index is None and st.session_state.messages:
                logging.info("New chat initiated. Saving new chat.")
                new_chat = {
                    "title": utils.generate_chat_title(st.session_state.messages[0]["content"], llm, prompts),
                    "messages": st.session_state.messages
                }
                st.session_state.chat_history.insert(0, new_chat)
                st.session_state.current_chat_index = 0
                save_chat_history(config.local_Flag)
                logging.info("New chat saved to chat history.")

            # Modify this section in your sidebar code to add the button with the icon
            with st.sidebar:
                logging.info("Displaying chat history in the sidebar.")
                
                col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                
                with col1:
                    st.markdown('<p style="font-size:16px; color: grey;">Chat History</p>', unsafe_allow_html=True)
                
                with col2:
                    # Button to create a new chat
                    st.button("✎", key="new_chat", help="New Chat", on_click=new_chat_reset)
                
                with col3:
                    # Button to clear all chat titles and chat history
                    if st.button("🗑️", help="Clear all titles", on_click=clear_all_chat_titles, args=(config.local_Flag,)):
                        logging.info("Clear all titles button clicked.")

                # Check if the chat history is empty
                if not st.session_state.chat_history:
                    st.write("No chat history available.")  # Display message when chat history is empty
                else:
                    # Display the cleaned-up chat history
                    for i, chat in enumerate(st.session_state.chat_history):
                        col1, col2, col3, col4 = st.columns([3, 1, 1, 1])

                        if st.session_state.edit_index == i:
                            new_title = col1.text_input("Edit Title", value=chat["title"], key=f"edit_{i}")
                            if col2.button("Save", key=f"save_{i}"):
                                edit_chat_title(i, new_title, config.local_Flag)
                        else:
                            if col1.button(chat["title"], key=f"chat_{i}"):
                                st.session_state.messages = chat["messages"]
                                st.session_state.question_asked = True
                                st.session_state.current_chat_index = i
                                st.rerun()

                            # Use chat title as the filename
                            sanitized_title = sanitize_filename(chat["title"])
                            download_filename = f"{sanitized_title}.txt"
                            formatted_chat = format_chat_history_for_download(chat)

                            with col2:
                                st.download_button(
                                    label="📥",  # Display icon
                                    data=formatted_chat,
                                    file_name=download_filename,
                                    mime="text/plain",
                                    help="Download chat as text file"
                                )

                            # Other buttons (e.g., delete and edit)
                            if col3.button("🚮", key=f"delete_{i}"):
                                delete_chat_history(i, config.local_Flag)

                            if col4.button("📝", key=f"edit_{i}"):
                                st.session_state.edit_index = i
                                st.rerun()

        # Display buttons only if the button_triggered flag is not set
        #if st.session_state.reset and len(st.session_state["responses"]) <= 1 and \
        #        (st.session_state.current_chat_index is None or not st.session_state.chat_history[st.session_state.current_chat_index].get("button_triggered", False)):
            # Check if the current chat is empty before displaying buttons
        if st.session_state.reset and len(st.session_state["responses"]) <= 1 and \
    (st.session_state.current_chat_index is None or not st.session_state.chat_history[st.session_state.current_chat_index].get("button_triggered", False)) and \
    (st.session_state.current_chat_index is None or not st.session_state.chat_history[st.session_state.current_chat_index]["messages"]):

            logging.info("Displaying preset buttons for user query selection.")
            col1, col2 = st.columns(2)
            with col1:
                st.button("Details of Central Administrative Tribunal's order?", use_container_width=100, on_click=btn_b_callback_1)
                st.button("legal provisions invoked in C.C.No.1369 of 2022?", use_container_width=100, on_click=btn_b_callback_2)
            with col2:
                st.button("Significance of Section 50 of the National Housing Bank Act?", use_container_width=100, on_click=btn_b_callback_3)
                st.button("What was the appeals filed by NDMC and DSGMC?", use_container_width=100, on_click=btn_b_callback_4)

        # Handle Button Queries
        if any(st.session_state.button_list):
            logging.info("Handling button-triggered query.")
            button_queries = {
                "button1": "Details of Central Administrative Tribunal's order?",
                "button2": "legal provisions invoked in C.C.No.1369 of 2022?",
                "button3": "Significance of Section 50 of the National Housing Bank Act?",
                "button4": "What was the appeals filed by NDMC and DSGMC?"
            }

            if st.session_state.button_list[0]:
                clicked_button = "button1"
            elif st.session_state.button_list[1]:
                clicked_button = "button2"
            elif st.session_state.button_list[2]:
                clicked_button = "button3"
            elif st.session_state.button_list[3]:
                clicked_button = "button4"

            query = button_queries.get(clicked_button, "Default Query")
            logging.info(f"Button triggered with query: {query}")
            if query:
                # Handle the query and set button_triggered to True
                handle_button_query(query, button_flag=True, vectorstore=vectorstore, client=client, llm=llm, local_flag = config.local_Flag, prompts = prompts)
                logging.info(f"Processed query: {query}")

        # Stream chat messages
        # Stream chat messages
        logging.info("Streaming chat messages.")
        for idx, message in enumerate(st.session_state.messages):
            if message["role"] == "user":
                with st.chat_message("user", avatar="static/human.png"):
                    st.markdown(message["content"])
            elif message["role"] == "assistant":
                full_response = message["content"]
                with st.chat_message("assistant", avatar="static/bot.png"):
                    st.markdown(full_response)                 
                    # Add copy to clipboard button with a unique key
                    if st_copy_to_clipboard(full_response,):
                        st.toast("Copied to clipboard!", icon='✅')

        # Input handler for free text queries
        if query := st.chat_input("Type your query here...", on_submit=clear_query):
            try:
                logging.info("Typing Chatbot initiated...")
                st.session_state.messages.append({"role": "user", "content": query})

                # Display user message immediately
                with st.chat_message("user", avatar="static/human.png"):
                    st.markdown(query)

                # Generate assistant response and stream it
                with st.chat_message("assistant", avatar="static/bot.png"):
                    logging.info("Starting to generate assistant response.")
                    response = stream_response(query, vectorstore, client, llm, prompts)
                    logging.info(f"Assistant response generated: {response}")

                # Append the assistant's response to the messages
                st.session_state.messages.append({"role": "assistant", "content": response})

                # Only manage chat history if the flag is True
                if use_chat_history:
                    if st.session_state.current_chat_index is not None:
                        logging.info("Updating existing chat history with new messages.")
                        st.session_state.chat_history[st.session_state.current_chat_index]["messages"] = st.session_state.messages
                        move_chat_to_top(st.session_state.current_chat_index, config.local_Flag)
                    else:
                        # If it's a new chat, create a new entry in the chat history
                        logging.info("Saving new chat history.")
                        new_chat = {
                            "title": utils.generate_chat_title(query, llm, prompts),
                            "messages": st.session_state.messages
                        }
                        st.session_state.chat_history.insert(0, new_chat)
                        st.session_state.current_chat_index = 0

                    # Save the chat history after updating the current chat index
                    save_chat_history(config.local_Flag)

                # Trigger a refresh after everything has been processed
                st.rerun()
            except Exception as e:
                logging.error(f"Error handling user query: {e}", exc_info=True)
    
    except Exception as e:
        logging.error(f"Unexpected error occurred in main(): {e}", exc_info=True)

if __name__ == '__main__':
    main()
