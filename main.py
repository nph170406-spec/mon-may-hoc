from src.Pipeline import Pipeline

pipeline = Pipeline()

result = pipeline.run("data/spam.csv")

print("\nVí dụ vector TF-IDF:")

print(list(result["x_train"][0].items())[:8])
