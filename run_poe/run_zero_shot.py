import os
import glob
import csv
import re

import pandas as pd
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
CSV_FILE = "zero_shot_output_reasoning_only.csv"

def process_response(text):
    text= text.replace('*Thinking...*','')
    pattern = r'(?m)^(?:>.*(?:\n|$))+'

    reasoning = re.findall(pattern, text)
    # 1. CUT THE TEXT (Remove the thinking part)
    # re.sub replaces the matched pattern with an empty string
    final_answer = re.sub(pattern, '', text).strip()

    print("--- Final Answer Only ---")
    print(final_answer)
    return final_answer, reasoning


def process_prompts():
    # Initialize the CSV file and write the header row
    with open(CSV_FILE, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(["id", "response", "reasoning", "score"])

    df= pd.read_csv("test_questions_en.csv")

    i=1
    for question in list(df['question']):
        prompt_text=f"""You are a legal expert specializing in the 1996 Revised European Social Charter. 
            Answer the question using ONLY your knowledge. DO NOT ACCESS THE INTERNET.\n
            When building your answer, be aware of the following hierarchy of sources: \n
            1. top level: sections of the Revised Charter, their appendix, and their interpretations;\n
            2. less relevant: immediate measures and decisions on the merits.\n 
            Include every relevant piece of information, do not add useless information. 
            If you don't know the answer, say so. 
            Cite the information you use to create your answer.\n 
            Your target user is a layperson. Adapt the language accordingly.\n
            Answer in English.\n\n
            Question:\n{question}\n\n
            Answer:"""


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
            bot_response, reasoning = process_response(bot_response)
            print(f"Reasoning:\n{reasoning}\n")
            print(f"Response:\n{bot_response}\n")
            r = Readability(bot_response)
            simplicity_score= r.flesch_kincaid()
            print(f"Simplicity Score: {simplicity_score}")
            # Append the row to the CSV file one by one
            # This ensures data is saved even if the script crashes halfway through
            with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow([i, bot_response, reasoning, simplicity_score])

        except Exception as e:
            print(f"An error occurred while processing ID {i}: {e}")

        i+=1


if __name__ == "__main__":

    process_prompts()
    print(f"Processing complete. Data saved to {CSV_FILE}.")