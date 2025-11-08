import numpy as np 
import pandas as pd
import sqlite3
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

# Try to import Hugging Face libraries (optional for LLaMA inference)
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not installed. LLaMA-3 features will be skipped.")
    print("To install: pip install transformers torch accelerate\n")

print("=" * 80)
print("SQLite Data Preprocessing with LLaMA-3 Explanation Generation")
print("=" * 80)

# ---------------------------
# Paths Setup
# ---------------------------
ROOT = Path(__file__).resolve().parent
# ROOT = Path(__file__).resolve().parent / "EE6405_Final_Project"
DB_PATH = ROOT / "data" / "raw" / "AmItheAsshole.sqlite"
PREPROCESSED_DIR = ROOT / "data" / "preprocessed"
PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print(f"\nDatabase path: {DB_PATH}")
print(f"Output directory: {PREPROCESSED_DIR}")

# ---------------------------
# Load SQLite Database
# ---------------------------
print(f"\n{'='*80}")
print("STEP 1: Loading data from SQLite database")
print(f"{'='*80}")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found at: {DB_PATH}")

conn = sqlite3.connect(str(DB_PATH))

# Show available tables
query = "SELECT name FROM sqlite_master WHERE type='table';"
tables = pd.read_sql(query, conn)
print(f"\nAvailable tables: {tables['name'].tolist()}")

# View schema
print("\nSubmission table schema:")
submission_sample = pd.read_sql("SELECT * FROM submission LIMIT 1", conn)
print(f"Columns: {submission_sample.columns.tolist()}")

print("\nComment table schema:")
comment_sample = pd.read_sql("SELECT * FROM comment LIMIT 1", conn)
print(f"Columns: {comment_sample.columns.tolist()}")

# ---------------------------
# Extract Judging Comments
# ---------------------------
print(f"\n{'='*80}")
print("STEP 2: Extracting comments with judgment labels")
print(f"{'='*80}")

judging_comments = pd.read_sql("""
SELECT submission_id, message, score
FROM comment
WHERE message LIKE '%YTA%' OR message LIKE '%NTA%' OR message LIKE '%ESH%' OR message LIKE '%INFO%' OR message LIKE '%NAH%'
""", conn)

print(f"Found {len(judging_comments)} comments with judgment keywords")

# Extract label using regex
def extract_label(text):
    if pd.isna(text):
        return None
    match = re.search(r"\b(YTA|NTA|ESH|INFO|NAH)\b", str(text), re.IGNORECASE)
    return match.group(1).upper() if match else None

judging_comments["label"] = judging_comments["message"].apply(extract_label)

# Count extracted labels
print("\nLabel distribution in comments:")
print(judging_comments["label"].value_counts())

# ---------------------------
# Load Submissions
# ---------------------------
print(f"\n{'='*80}")
print("STEP 3: Loading submissions (posts)")
print(f"{'='*80}")

submissions = pd.read_sql("SELECT submission_id, title, selftext FROM submission", conn)
print(f"Loaded {len(submissions)} submissions")

# ---------------------------
# Merge Data
# ---------------------------
print(f"\n{'='*80}")
print("STEP 4: Merging submissions with comments")
print(f"{'='*80}")

merged = pd.merge(submissions, judging_comments, on="submission_id", how="inner")
print(f"Merged dataset size: {len(merged)} rows")

# ---------------------------
# Data Cleanup
# ---------------------------
print(f"\n{'='*80}")
print("STEP 5: Cleaning and formatting data")
print(f"{'='*80}")

# Drop unnecessary columns
merged.drop(columns=["submission_id", "title", "score"], inplace=True)

# Rename columns
data_df = merged.rename(columns={"message": "comment", "label": "stance", "selftext": "post"})

# Drop rows where 'stance' is null
print(f"Rows before filtering: {len(data_df)}")
data_df = data_df[data_df['stance'].notna() & data_df['stance'].astype(str).str.strip().ne('')].copy()
print(f"Rows after filtering (with valid stance): {len(data_df)}")

# Show stance distribution before mapping
print("\nStance distribution before mapping:")
print(data_df['stance'].value_counts())

# Relabel stance column
mapping = {'YTA': 'oppose', 'ESH': 'oppose', 'INFO': 'neutral', 'NAH': 'concur', 'NTA': 'concur'}
data_df['stance'] = data_df['stance'].astype(str).replace(mapping)

print("\nStance distribution after mapping:")
print(data_df['stance'].value_counts())

# ---------------------------
# Train/Test Split
# ---------------------------
print(f"\n{'='*80}")
print("STEP 6: Creating train/test split")
print(f"{'='*80}")

train_df, test_df = train_test_split(
    data_df, 
    test_size=0.2, 
    random_state=42, 
    stratify=data_df["stance"]
)

print(f"Train set size: {len(train_df)}")
print(f"Test set size: {len(test_df)}")

# Save CSVs
train_df.to_csv(PREPROCESSED_DIR / "redditAITA_train.csv", index=False)
test_df.to_csv(PREPROCESSED_DIR / "redditAITA_test.csv", index=False)
data_df.to_csv(PREPROCESSED_DIR / "redditAITA.csv", index=False)

print(f"\nSaved preprocessed data:")
print(f"  - {PREPROCESSED_DIR / 'redditAITA.csv'}")
print(f"  - {PREPROCESSED_DIR / 'redditAITA_train.csv'}")
print(f"  - {PREPROCESSED_DIR / 'redditAITA_test.csv'}")

# Close database connection
conn.close()
print("\nDatabase connection closed.")

# ---------------------------
# Load LLaMA-3 Model (Optional)
# ---------------------------
if TRANSFORMERS_AVAILABLE:
    print(f"\n{'='*80}")
    print("STEP 7: Loading LLaMA-3 Model for Explanation Generation")
    print(f"{'='*80}")

    # Model choice: use 'meta-llama/Meta-Llama-3-8B-Instruct' or smaller variant if memory is limited
    # Note: You'll need Hugging Face authentication and model access
    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"

    try:
        print(f"\nLoading model: {model_name}")
        print("This may take several minutes on first run...")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Set pad token if not already set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            device_map="auto", 
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        
        print("Model loaded successfully!")
        
        # Hugging Face text generation pipeline
        llm_pipe = pipeline(
            "text-generation", 
            model=model, 
            tokenizer=tokenizer, 
            max_new_tokens=200, 
            temperature=0.7,
            do_sample=True
        )
        
        # ---------------------------
        # Function to generate explanation
        # ---------------------------
        def generate_explanation(post, comment, label):
            """Generate explanation for why a comment has a specific stance label."""
            # Truncate long posts/comments to avoid token limits
            post_truncated = post[:500] if len(post) > 500 else post
            comment_truncated = comment[:300] if len(comment) > 300 else comment
            
            prompt = f"""You are an NLP assistant analyzing Reddit AITA (Am I The Asshole) posts.

Given a post, a comment, and a stance label, explain why the comment belongs to that label.

Post: "{post_truncated}"
Comment: "{comment_truncated}"
Label: "{label}"

Explanation:"""
            
            try:
                output = llm_pipe(prompt, max_new_tokens=150)[0]['generated_text']
                # Extract only the explanation part after the prompt
                explanation = output.split("Explanation:")[-1].strip()
                return explanation
            except Exception as e:
                return f"Error generating explanation: {str(e)}"
        
        # ---------------------------
        # Generate explanations for sample data
        # ---------------------------
        print(f"\n{'='*80}")
        print("STEP 8: Generating explanations for sample data")
        print(f"{'='*80}")
        
        # Select a small sample for demonstration (e.g., 5 rows)
        sample_size = min(5, len(train_df))
        print(f"\nGenerating explanations for {sample_size} samples...")
        
        sample_df = train_df.head(sample_size).copy()
        
        for idx, row in sample_df.iterrows():
            print(f"\nProcessing row {idx + 1}/{sample_size}...")
            explanation = generate_explanation(row["post"], row["comment"], row["stance"])
            sample_df.at[idx, "explanation"] = explanation
        
        # Display results
        print(f"\n{'='*80}")
        print("Sample Results with Explanations:")
        print(f"{'='*80}\n")
        
        for idx, row in sample_df.iterrows():
            print(f"--- Sample {idx + 1} ---")
            print(f"Post: {row['post'][:100]}...")
            print(f"Comment: {row['comment'][:100]}...")
            print(f"Stance: {row['stance']}")
            print(f"Explanation: {row['explanation']}")
            print()
        
        # Optionally save the sample with explanations
        sample_output_path = PREPROCESSED_DIR / "sample_with_explanations.csv"
        sample_df.to_csv(sample_output_path, index=False)
        print(f"Saved sample with explanations to: {sample_output_path}")
        
    except Exception as e:
        print(f"\nWarning: Could not load LLaMA-3 model: {str(e)}")
        print("Skipping explanation generation step.")
        print("\nPossible reasons:")
        print("  1. Model requires Hugging Face authentication")
        print("  2. Insufficient GPU memory")
        print("  3. Model name may have changed")
        print("\nTo use LLaMA-3, ensure:")
        print("  - You have accepted the model license on Hugging Face")
        print("  - You're logged in: huggingface-cli login")
        print("  - You have sufficient GPU memory (recommended: 16GB+ VRAM)")
else:
    print(f"\n{'='*80}")
    print("STEP 7: Skipping LLaMA-3 Model (transformers not installed)")
    print(f"{'='*80}")
    print("Install with: pip install transformers torch accelerate")

print(f"\n{'='*80}")
print("Processing Complete!")
print(f"{'='*80}")
