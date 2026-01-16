from huggingface_hub import snapshot_download
import os

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

MODEL_ID = "google/gemma-3-4b-it"

print("🚀 Fast downloading Gemma 3 4B (~8.6 GB)")
print("• Parallel download enabled")
print("• Resume supported")
print("• Safe to interrupt\n")

snapshot_download(
    repo_id=MODEL_ID,
    resume_download=True,
    local_dir_use_symlinks=False,
)

print("\nDownload completed successfully!")