import streamlit as st
import json
from io import StringIO
from PIL import Image
import os
import utils
import config
import logging

# Inject custom CSS to style the chat boxes
def add_custom_css():
    st.markdown("""
        <style>
        .chat-box {
            border: 1px solid #D3D3D3;
            padding: 10px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
        }
        .chat-title {
            font-size: 18px;
            font-weight: bold;
            margin-bottom: 10px;
        }
        .vertical-line {
            border-left: 2px solid #D3D3D3;
            height: 100%;
            margin: 0 15px;
        }
        </style>
        """, unsafe_allow_html=True)

# Update the local prompts.json file
def update_local_prompts(response):
    try:
        local_prompt_path = config.local_prompt_path
        with open(local_prompt_path, "r") as f:
            prompts_data = json.load(f)

        # Update the prompts.json file locally with the feedback
        if "metadata_prompt" in prompts_data:
            additional_instructions_marker = "ADDITIONAL INSTRUCTIONS"
            if additional_instructions_marker in prompts_data["metadata_prompt"]:
                # Insert the feedback response after the marker
                prompts_data["metadata_prompt"] = prompts_data["metadata_prompt"].replace(
                    additional_instructions_marker,
                    f"{additional_instructions_marker}\n\n# {response}"
                )
            else:
                # If "ADDITIONAL INSTRUCTIONS" is not present, add it at the end of metadata_prompt
                prompts_data["metadata_prompt"] += f"\n\n{additional_instructions_marker}\n\n# {response}"

        # Save the updated prompts.json file locally
        with open(local_prompt_path, "w") as f:
            json.dump(prompts_data, f, indent=2)

        logging.info("Local prompts.json updated successfully.")
    except Exception as e:
        st.error(f"Error updating local prompts.json: {e}")

# Update prompts.json in Google Cloud Storage
def fetch_and_update_prompts_in_gcs(response):
    try:
        bucket = utils.init_gcs_client()
        blob = bucket.blob(config.cloud_prompt_directory)

        # Download prompts.json content
        prompts_content = blob.download_as_text()
        prompts_data = json.loads(prompts_content)

        # Append feedback response under the "ADDITIONAL INSTRUCTIONS" section in the metadata_prompt
        if "metadata_prompt" in prompts_data:
            additional_instructions_marker = "ADDITIONAL INSTRUCTIONS"
            if additional_instructions_marker in prompts_data["metadata_prompt"]:
                # Insert the feedback response after the marker
                prompts_data["metadata_prompt"] = prompts_data["metadata_prompt"].replace(
                    additional_instructions_marker,
                    f"{additional_instructions_marker}\n\n# {response}"
                )
            else:
                # If "ADDITIONAL INSTRUCTIONS" is not present, add it at the end of metadata_prompt
                prompts_data["metadata_prompt"] += f"\n\n{additional_instructions_marker}\n\n# {response}"

        # Upload the updated file back to Google Cloud Storage
        blob.upload_from_string(json.dumps(prompts_data, indent=2))

        logging.info("Prompts.json updated successfully in GCS.")
    except Exception as e:
        st.error(f"Error updating prompts in GCS: {e}")

# Fetch and update the prompts.json file locally or on Google Cloud Storage
def fetch_and_update_prompts(response):
    if config.prompt_local_flag:
        # Update the local prompts.json
        update_local_prompts(response)
    else:
        # Update prompts.json in GCS
        fetch_and_update_prompts_in_gcs(response)

def feedback_callback():
    # Only toggle feedback state without clearing metadata or classification content
    st.session_state.response_show = True

def main():
    # Set the header of the main page
    im = Image.open('static/SCI_logo_small.png')
    st.set_page_config(page_title="Document Metadata Extraction", page_icon=im)

    # Add the custom CSS for outlined chat boxes
    add_custom_css()

    # Fetch prompts dynamically from Google Cloud
    prompts_data = utils.fetch_prompts()

    # Create two columns: one for the logo and one for the title
    col1, col2 = st.columns([1, 7])  # Adjust the width ratios as needed

    with col1:
        st.image('static/SCI_logo.png', width=50)  # Logo on the left

    with col2:
        st.title('Document Metadata Extraction')  # Title on the right

    # Initialize session states if not already present
    if 'login_token' not in st.session_state:
        st.session_state.login_token = True

    if 'processed_file' not in st.session_state:
        st.session_state.processed_file = False
        st.session_state.metadata_content = ""
        st.session_state.classification_content = ""
        st.session_state.feedback = ""
        st.session_state.show_feedback = False
        st.session_state.feedback_option = None
        st.session_state.response_show = False
        if 'feedback_history' not in st.session_state:
            st.session_state.feedback_history = []  # Initialize feedback history list

    if not st.session_state.login_token:
        token = True
        if token:
            st.session_state.login_token = token
            st.rerun()
    else:
        # Upload the PDF file
        uploaded_file = st.file_uploader("Upload the PDF files", 
                                         type=['pdf'],
                                         accept_multiple_files=False,
                                        )

        if (uploaded_file is not None) and (not st.session_state.processed_file):
            # Chunk the PDF document
            text_chunks, metadata_list = utils.chunk_pdf_documents(uploaded_file)

            # Load the LLM model
            llm = utils.load_stream_llm()
            normal_llm = utils.load_llm()

            # Create three columns to display chat messages side by side with a vertical line in the middle
            col1, col2, col3 = st.columns([1, 0.05, 1])  # Create a narrow column for the vertical line

            with col1:
                # Title for the first chat box
                st.markdown('<div class="chat-title">Metadata</div>', unsafe_allow_html=True)
                st.markdown('<div class="chat-box">', unsafe_allow_html=True)
                with st.chat_message("assistant", avatar="static/bot.png"):
                    # Generate metadata
                    if st.session_state.metadata_content == "":
                        # Fetch metadata_prompt from the prompts.json data
                        metadata_prompt = prompts_data.get("metadata_prompt", "")
                        st.session_state.metadata_content = utils.generate_metadata_from_document(
                            llm,
                            metadata_prompt,
                            text_chunks
                        )
                st.markdown('</div>', unsafe_allow_html=True)

            # Insert the vertical line using markdown
            with col2:
                st.markdown('<div class="vertical-line"></div>', unsafe_allow_html=True)

            with col3:
                # Title for the second chat box
                st.markdown('<div class="chat-title">Document Classification</div>', unsafe_allow_html=True)
                st.markdown('<div class="chat-box">', unsafe_allow_html=True)
                with st.chat_message("assistant", avatar="static/bot.png"):
                    # Generate document classification
                    if st.session_state.classification_content == "":
                        # Fetch document_classification_prompt from the prompts.json data
                        document_classification_prompt = prompts_data.get("document_classification_prompt", "")
                        st.session_state.classification_content = utils.generate_metadata_from_document(
                        llm,
                        document_classification_prompt,
                        text_chunks
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            # Store the processed state and enable feedback section
            st.session_state.processed_file = True
            st.session_state.show_feedback = True
            st.session_state.response_show = True

        # If the file has been processed, show the download button
        if st.session_state.processed_file:
            # Combine metadata and classification into one file
            combined_content = f"--- METADATA ---\n{st.session_state.metadata_content}\n\n--- DOCUMENT CLASSIFICATION ---\n{st.session_state.classification_content}"

            # Download the combined file
            file_download = st.download_button(
                label='Download Combined Report',
                data=combined_content,
                file_name=f'{uploaded_file.name}_combined_report.txt'
            )

            if file_download:
                st.write("File Downloaded!")
            st.session_state.processed_file = False

        # Feedback Section (shown only if processed_file is True)
        if st.session_state.show_feedback and st.session_state.response_show:
            st.markdown("### Do you want to provide any feedback?")

            with st.form(key='feedback_form'):
                feedback_text = st.text_area("Your Feedback:", key="feedback_text")
                submit_button = st.form_submit_button("Submit")
                if submit_button:
                    st.session_state.feedback = feedback_text
                    st.session_state.feedback_history.append(feedback_text)  # New: append feedback to history
                    response = utils.prompt_generator(feedback_text, normal_llm, prompts_data["feedback_prompt"])
                    
                    # Append response to "ADDITIONAL INSTRUCTIONS" in metadata_prompt of prompts.json
                    fetch_and_update_prompts(response)
                    
                    st.write("Thank you for your feedback!")

if __name__ == "__main__":
    main()
