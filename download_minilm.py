from huggingface_hub import snapshot_download

model_id = "sentence-transformers/all-MiniLM-L6-v2"

local_path = snapshot_download(
    repo_id=model_id,
    local_dir=r"C:\Users\Lenovo\AI-Models\all-MiniLM-L6-v2"
)

print("MiniLM downloaded successfully!")
print(local_path)