import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import re

# ---------------------------
# Load your CSV
# ---------------------------
# csv_file_path = "reddit_posts_and_comments.csv"
csv_file_path = "/opt/tiger/MLLM_AUTO_EVALUATE_PIPELINE/EE6405_Final_Project/data/preprocessed/redditAITA_test.csv"
df = pd.read_csv(csv_file_path)
df = df.dropna(subset=['post_text', 'comment_text', 'stance']).reset_index(drop=True)

# ---------------------------
# Load LLaMA-3 Instruct
# ---------------------------
# Use meta-llama/Llama-3-8b-Instruct or smaller variant
# model_name = "meta-llama/Llama-3-8b-Instruct"
model_name = "Qwen/Qwen3-4B-Instruct-2507"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",        # Automatically assigns GPU/CPU
    torch_dtype=torch.float16 # Save memory
)

llm_pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=150,
    temperature=0
)

# ---------------------------
# Define prompt for label prediction & explanation
# ---------------------------
def generate_label_and_explanation(post, comment):
    prompt = f"""
You are an NLP assistant. Given a Reddit post and a comment, predict the stance of the comment (choose from: concur, oppose, neutral) and explain why.

Post: "{post}"
Comment: "{comment}"

Output format:
Label: <concur/oppose/neutral>
Explanation: <explanation>
"""
    output = llm_pipe(prompt)[0]['generated_text']
    
    # Extract Label and Explanation using regex
    label_match = re.search(r"Label:\s*(concur|oppose|neutral)", output, re.IGNORECASE)
    explanation_match = re.search(r"Explanation:\s*(.*)", output, re.IGNORECASE | re.DOTALL)
    
    label = label_match.group(1).lower() if label_match else None
    explanation = explanation_match.group(1).strip() if explanation_match else None
    return label, explanation

# ---------------------------
# Example: run on first 5 rows
# ---------------------------
results = []
for i, row in df.head(5).iterrows():
    label, explanation = generate_label_and_explanation(row['post_text'], row['comment_text'])
    results.append({
        "post": row['post_text'],
        "comment": row['comment_text'],
        "true_label": row['stance'],
        "predicted_label": label,
        "explanation": explanation
    })

results_df = pd.DataFrame(results)
print(results_df)

# ---------------------------
# Optional: save results
# ---------------------------
results_df.to_csv("reddit_llama3_predictions.csv", index=False)