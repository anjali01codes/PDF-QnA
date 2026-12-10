from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    "What is artificial intelligence?",
    "AI is a technology that allows computers to perform tasks that normally require human intelligence.",
    "I like eating pizza."
]

embeddings = model.encode(texts)

print("Number of texts:", len(embeddings))
print("Embedding shape:", embeddings.shape)