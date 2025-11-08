import kagglehub
import os
import shutil

# Set the target directory
target_dir = "/opt/tiger/MLLM_AUTO_EVALUATE_PIPELINE/EE6405_Final_Project/data/raw"

# Create directory if it doesn't exist
os.makedirs(target_dir, exist_ok=True)

# Option 1: Set kaggle cache directory (if supported)
# os.environ['KAGGLE_DATA_DIR'] = target_dir

# Download latest version (this will download to kagglehub's default cache)
path = kagglehub.dataset_download("jianloongliew/reddit")

print("Downloaded to:", path)

# Copy files from the download location to your target directory
if os.path.exists(path):
    print(f"Copying files from {path} to {target_dir}...")
    
    # Copy all files from the download path to target directory
    for item in os.listdir(path):
        source = os.path.join(path, item)
        destination = os.path.join(target_dir, item)
        
        if os.path.isfile(source):
            shutil.copy2(source, destination)
            print(f"  Copied: {item}")
        elif os.path.isdir(source):
            shutil.copytree(source, destination, dirs_exist_ok=True)
            print(f"  Copied directory: {item}")
    
    print(f"\nAll files copied to: {target_dir}")
else:
    print("Error: Download path not found")