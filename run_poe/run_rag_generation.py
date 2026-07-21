import os
import glob
import csv
import re
from openai import OpenAI
from readability import Readability
from tqdm import tqdm

# Initialize the Poe API client using the OpenAI Python library
# Make sure your POE_API_KEY environment variable is set
client = OpenAI(
    api_key="sk-poe-yI5MFwNU5IEscfJK-St8Rq6oMJoW-A580MBDO1PTBp8",
    base_url="https://api.poe.com/v1"
)

# Set the target model to the Mistral bot on Poe
# Note: Ensure this exactly matches the bot handle on Poe (e.g., "Mistral-Small")
# MODEL_NAME = "Mistral-Small"
MODEL_NAME = "Mistral-Small-4"
#CSV_FILE = "flat_rag_prompts.csv"
CSV_FILE= "graph_rag_outputs_raw.csv"

def process_response(text):
    text= text.replace('*Thinking...*','')
    pattern = r'(?m)^(?:>.*(?:\n|$))+'

    # 1. CUT THE TEXT (Remove the thinking part)
    # re.sub replaces the matched pattern with an empty string
    final_answer = re.sub(pattern, '', text).strip()

    print("--- Final Answer Only ---")
    print(final_answer)
    return final_answer

def call_poe(prompt_text, prompt_id):
    bot_response = ""
    try:
        # Call the Poe API
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.3,
            messages=[
                {"role": "user", "content": prompt_text}
            ]
        )

        # Extract the response text
        bot_response = response.choices[0].message.content
        bot_response = process_response(bot_response)
        print(f"Response:\n{bot_response}\n")
        r = Readability(bot_response)
        simplicity_score = r.flesch_kincaid()
        print(f"Simplicity Score: {simplicity_score}")
        # Append the row to the CSV file one by one
        # This ensures data is saved even if the script crashes halfway through
        with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([prompt_id, bot_response, simplicity_score])
    except Exception as e:
        print(f"An error occurred while processing ID {prompt_id}: {e}")

    return bot_response

def process_prompts():
    # Initialize the CSV file and write the header row
    with open(CSV_FILE, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(["id", "response", "score"])

    # Find all text files in the current directory matching "prompt_[id].txt"
    file_pattern = "graph_rag_prompts/prompt_*.txt"
    prompt_files = glob.glob(file_pattern)

    if not prompt_files:
        print("No files matching 'prompt_[id].txt' were found.")
        return

    for filepath in tqdm(prompt_files):
        # Extract the ID from the filename using regex
        filename = os.path.basename(filepath)
        match = re.search(r'prompt_(.+)\.txt', filename)

        if match:
            prompt_id = match.group(1)

            # Read the prompt text from the file
            with open(filepath, 'r', encoding='utf-8') as f:
                prompt_text = f.read().strip()

            if not prompt_text:
                print(f"File {filename} is empty. Skipping.")
                continue

            print(f"--- Processing ID: {prompt_id} ---")

            bot_response = call_poe(prompt_text, prompt_id)
            if not bot_response.endswith("."):
                print(f"Retrying ID: {prompt_id} with response: {bot_response}")



if __name__ == "__main__":
    process_prompts()
    print(f"Processing complete. Data saved to {CSV_FILE}.")