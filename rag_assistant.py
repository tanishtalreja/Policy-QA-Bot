import pandas as pd

# Sample Gen AI LLM evaluation & token usage dataset
data = {
    "model_name": ["GPT-4o", "Llama-3-8B", "Gemini-Pro", "Mistral-7B"],
    "task_type": ["RAG_QA", "Summarization", "RAG_QA", "Code_Gen"],
    "latency_ms": [850, 320, 610, 290],
    "accuracy_score": [0.94, 0.86, 0.92, 0.84]
}

df = pd.DataFrame(data)

# Filter high-accuracy models (> 0.90) using Pandas
top_models = df[df["accuracy_score"] > 0.90]
print("Top Performing Gen AI Models:")
print(top_models)

# Average latency by task type
print("\nAverage Latency (ms) by Task:")
print(df.groupby("task_type")["latency_ms"].mean())
