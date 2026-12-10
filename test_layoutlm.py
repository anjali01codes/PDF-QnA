from transformers import pipeline

pipe = pipeline(
    "document-question-answering",
    model="impira/layoutlm-document-qa"
)

questions = [
    "What is the company name?",
    "What is the date?",
    "What is the total amount?"
]

for q in questions:
    result = pipe("invoice.jpg", q)
    print(f"\nQuestion: {q}")
    print(result)