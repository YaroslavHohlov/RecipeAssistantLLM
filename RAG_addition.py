from sentence_transformers import SentenceTransformer
import torch
import json

# model selection
# all-MiniLM-L6-v2: small, fast, works well for semantic text search
# has 384-dimensional embedding
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "cpu" # or 'cuda' if GPU is available (I needed 3.4GB of memory), so I worked with CPU because it didn't fit

model = SentenceTransformer(MODEL_NAME, device=DEVICE)

import pandas as pd
import numpy as np
import faiss
import ast

DATA_PATH = "recipes.csv"
INDEX_PATH = "faiss.index"
META_PATH = "recipes_meta.parquet"

# Loading and processing
df = pd.read_csv(DATA_PATH)
for col in ["ingredients", "NER"]:
    df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
df["recipe"] = df["recipe"].fillna("")
df["title"] = df["title"].fillna("").astype(str)

# Embedding corpus (Title + NER + Recipe)
def build_corpus_text(row):
    return f"Title: {row['title']}\nIngredients: {', '.join(row['NER'])}\nRecipe: {row['recipe']}"

corpus = [build_corpus_text(row) for _, row in df.iterrows()]

# Embeddings
embs = model.encode(corpus, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

# FAISS index
d = embs.shape[1]
index = faiss.IndexFlatIP(d)
index.add(embs)

#Metadata preservation
df.to_parquet(META_PATH, index=False)
faiss.write_index(index, INDEX_PATH)
np.save("embeddings.npy", embs)


def rag_query_from_ingredients(user_ingredients: str, k: int = 5):
    """
    User gives a list of ingredients: "I have chicken, carrots, onions. What can I cook?"
    """
    import ollama

    # 1. Embed user's ingredients
    user_text = f"Ingredients: {user_ingredients}"
    q_emb = model.encode([user_text], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    # 2. FAISS search
    scores, idxs = index.search(q_emb, k)
    results = []
    for score, i in zip(scores[0], idxs[0]):
        if i == -1: continue
        row = df.iloc[int(i)]
        results.append({
            "title": row["title"],
            "NER": row["NER"],
            "ingredients": row["ingredients"],
            "recipe": row["recipe"],
            "score": float(score)
        })

    # 3. Creating a prompt for LLM
    context = "\n".join([f"- {r['title']} (ingredients: {', '.join(r['NER'])})" for r in results])
    prompt = f"""
I have these ingredients: {user_ingredients}.
From the following recipes, suggest which ones I can cook with them:

{context}

Return a JSON list with fields: "title", "recipe_suggestion"
"""
    response = ollama.chat(model="mistral", messages=[{"role":"user","content":prompt}])
    answer_data = parse_ollama_response(response)

    # accurate printing of the result
    if isinstance(answer_data, list):
        for r in answer_data:
            print(f"Title: {r.get('title','')}")
            print(f"Recipe suggestion: {r.get('recipe_suggestion','')}\n")
    else:
        print(answer_data.get("text", answer_data))



def rag_query_recipe(title: str, query_type: str = "cook"):
    """
    query_type: "cook" -> How to cook XYZ?
                "ingredients" -> What ingredients do I need for XYZ?
    """
    import ollama

    # Retrieve recipe from FAISS by title
    q_emb = model.encode([f"Title: {title}"], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_emb, 1)
    i = idxs[0][0]
    if i == -1:
        return {"error": f"Recipe '{title}' not found."}
    row = df.iloc[int(i)]

    # Construct prompt
    if query_type == "cook":
        prompt = f"""
You are a cooking assistant.
Using the following recipe, explain step-by-step how to cook it:

Title: {row['title']}
Ingredients: {', '.join(row['NER'])}
Recipe steps: {row['recipe']}

Return structured JSON with fields: "title", "recipe"
"""
    elif query_type == "ingredients":
        prompt = f"""
You are a cooking assistant.
Using the following recipe, list all ingredients needed:

Title: {row['title']}
Ingredients: {', '.join(row['NER'])}

Return structured JSON with fields: "title", "ingredients"
"""
    else:
        return {"error": "query_type must be 'cook' or 'ingredients'"}

    response = ollama.chat(model="mistral", messages=[{"role":"user","content":prompt}])
    answer_data = parse_ollama_response(response)

    if "recipe" in answer_data:
        print("Title:", answer_data.get("title",""))
        recipe_steps = answer_data["recipe"]
        
        # if recipe is a string, output as text
        if isinstance(recipe_steps, str):
            print(recipe_steps)
        elif isinstance(recipe_steps, list):
            for step in recipe_steps:
                # additional dictionary check
                if isinstance(step, dict):
                    print(f"{step.get('step','?')}. {step.get('instruction','')}")
                else:
                    print(step) 




def parse_ollama_response(response):
    """
    Розпарсити JSON-відповідь від Ollama та повернути dict або fallback рядок.
    """
    try:
        data = json.loads(response.message.content)
        return data
    except Exception as e:
        # if JSON is invalid, return text
        return {"text": response.message.content}

if __name__ == "__main__":
    query = input("Ask me (e.g. 'How to cook Zucchini Casserole?', 'What ingredients do I need for XYZ?', or 'I have chicken, carrots. What can I cook?')\nYour query: ")

    if query.lower().startswith("how to cook"):
        title = query[11:].strip()
        answer = rag_query_recipe(title, query_type="cook")
    elif query.lower().startswith("what ingredients"):
        title = query.split("for")[-1].strip()
        answer = rag_query_recipe(title, query_type="ingredients")
    elif query.lower().startswith("i have"):
        ing_part = query[6:].split("What can I cook")[0].strip()
        answer = rag_query_from_ingredients(ing_part)
    else:
        print("Query not recognized. Use one of the supported formats.")
        exit()

    # print structured response
    if answer is not None:
        if isinstance(answer, dict) or isinstance(answer, list):
            print(answer)
        else:
            # Ollama ChatResponse
            answer_data = parse_ollama_response(answer)
            if isinstance(answer_data, list):
                for r in answer_data:
                    print(f"Title: {r.get('title','')}")
                    print(f"Recipe suggestion: {r.get('recipe_suggestion','')}\n")
            elif "recipe" in answer_data:
                print("Title:", answer_data.get("title",""))
                print("\nRecipe steps:")
                for step in answer_data["recipe"]:
                    print(f"{step['step']}. {step['instruction']}")
            elif "ingredients" in answer_data:
                print("Title:", answer_data.get("title",""))
                print("Ingredients:", ", ".join(answer_data.get("ingredients", [])))
            else:
                print(answer_data.get("text", answer_data))

