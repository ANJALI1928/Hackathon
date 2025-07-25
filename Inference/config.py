import os
from dotenv import load_dotenv
from datetime import datetime
load_dotenv()

date_string = datetime.today().strftime('%Y%m%d')

# Input/Output Directory
logger_directory = f"../../8_Logs/{date_string}/"
output_directory = "./Vectorstore_FAISS/"
local_prompt_path = "prompts.json"

# Flags
Flag = True     # If True, then it will enable the chat_history functionalities 
local_Flag = True    # If True, then the chat_history.json will be saved in the local system else in gcs cloud
prompt_local_flag = True   # If True, then we will use prompts.json in the local system else in gcs cloud

# API keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# GPT version: gpt-3.5-turbo (0.001, 0.002), gpt-4 (0.03, 0.06), gpt-4-1106-preview (0.01, 0.03)
openai_model_name = "gpt-3.5-turbo"
openai_embeddings_model_name = "text-embedding-ada-002"

# Conversational Buffer Memory
conversation_memory_limit = 3

# Vectorstore retrieved context count
retrieved_context_count = 7

# Cloud info
chat_history_bucket_name = "chat_history_json_file"
chat_history_json_file = 'chat_history.json' 
cloud_logger_directory = f'Daily Logs/{date_string}'
cloud_prompt_directory = 'Prompt Collection/prompts.json'

