from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen3-4B-Instruct-2507"

local_path = snapshot_download(
    repo_id=model_id,
    local_dir=r"C:\Users\Lenovo\AI-Models\Qwen3-4B-Instruct-2507"
)

print("\nModel downloaded successfully!")
print("Location:")
print(local_path)