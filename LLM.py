# =========================================
# LLM_recipe_assistant.py
# =========================================

import pandas as pd
import ast
import subprocess
import json
import re


def extract_json_from_ollama(raw_text: str):
    json_match = re.search(r'(\{.*\}|\[.*\])', raw_text, re.DOTALL)
    if json_match:
        return json_match.group(0)
    return None

# Dataset loading and preparation
# -------------------------------
df = pd.read_csv("recipes.csv")  # title, ingredients, NER, recipe

df["ingredients"] = df["ingredients"].apply(ast.literal_eval)
df["NER"] = df["NER"].apply(ast.literal_eval)

# Search for a recipe by name
# -------------------------------
def get_recipe_details(recipe_title: str):
    recipe = df[df["title"].str.lower() == recipe_title.lower()]
    if recipe.empty:
        return None
    return recipe.iloc[0]

#  Ollama LLM wrapper
# -------------------------------
def ask_ollama(prompt: str, model: str = "llama3:8b"):
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt,
        text=True,
        capture_output=True
    )
    return result.stdout.strip()

# Prompt for instructions
# -------------------------------
def llm_cook_instructions(recipe_title: str):
    recipe = get_recipe_details(recipe_title)
    if recipe is None:
        return {"error": f"Recipe '{recipe_title}' not found."}

    prompt = f"""
How to cook {recipe['title']}?

Here are the details:
- Ingredients: {recipe['NER']}
- Original recipe text: "{recipe['recipe']}"

Return JSON in this format:
{{
  "title": "{recipe['title']}",
  "ingredients": ["ingredient1", "ingredient2", "..."],
  "instructions": [
    {{
      "step": "Main step sentence",
      "description": "Optional explanation (may be empty)"
    }}
  ]
}}
"""
    raw_response = ask_ollama(prompt)
    json_text = extract_json_from_ollama(raw_response)
    if not json_text:
        return {"raw_response": raw_response}

    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return {"raw_response": raw_response}


# Prompt for ingredients
# -------------------------------
def llm_get_ingredients(recipe_title: str):
    recipe = get_recipe_details(recipe_title)
    if recipe is None:
        return {"error": f"Recipe '{recipe_title}' not found."}

    prompt = f"""
What ingredients do I need for {recipe['title']}?

Return JSON in this format:
{{
  "title": "{recipe['title']}",
  "ingredients": ["ingredient1", "ingredient2", "..."]
}}
"""
    raw_response = ask_ollama(prompt)
    json_text = extract_json_from_ollama(raw_response)
    if not json_text:
        return {"raw_response": raw_response}

    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return {"raw_response": raw_response}

# Formatting for printing
# -------------------------------

def pretty_print_ingredients(ingredients_json):
    if "raw_response" in ingredients_json:
        return ingredients_json["raw_response"]

    if isinstance(ingredients_json, dict) and "ingredients" in ingredients_json:
        unique_ings = list(dict.fromkeys(ingredients_json["ingredients"]))
        return "\n".join(f"- {ing}" for ing in unique_ings)
    return str(ingredients_json)

# Prompt for instructions + ingredients
# -------------------------------
def llm_cook_instructions(recipe_title: str):
    recipe = get_recipe_details(recipe_title)
    if recipe is None:
        return {"error": f"Recipe '{recipe_title}' not found."}

    prompt = f"""
How to cook {recipe['title']}?

Here are the details:
- Ingredients: {recipe['NER']}
- Original recipe text: "{recipe['recipe']}"

Return JSON in this format:
{{
  "title": "{recipe['title']}",
  "ingredients": ["ingredient1", "ingredient2", "..."],
  "instructions": [
    {{
      "step": "Main step sentence",
      "description": "Optional explanation (may be empty)"
    }}
  ]
}}
"""
    raw_response = ask_ollama(prompt)
    json_text = extract_json_from_ollama(raw_response)
    if not json_text:
        return {"raw_response": raw_response}

    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return {"raw_response": raw_response}

# Formatting
# -------------------------------
def pretty_print_cook(recipe_json):
    if "raw_response" in recipe_json:
        return recipe_json["raw_response"]

    out = []
    if "ingredients" in recipe_json:
        out.append("=== Ingredients ===")
        unique_ings = list(dict.fromkeys(recipe_json["ingredients"]))
        out.extend(f"- {ing}" for ing in unique_ings)
        out.append("")

    if "instructions" in recipe_json:
        out.append("=== Cook Instructions ===")
        seen = set()
        step_number = 1
        for step_dict in recipe_json["instructions"]:
            step_text = step_dict.get("step", "").strip()
            description = step_dict.get("description", "").strip()
            if step_text in seen or not step_text:
                continue
            seen.add(step_text)
            out.append(f"{step_number}. {step_text}")
            if description:
                out.append(f"   -> {description}")
            step_number += 1

    return "\n".join(out)


# Interface
# -------------------------------
if __name__ == "__main__":
    user_query = input("Ask me (e.g. 'How to cook Zucchini Casserole?' or 'What ingredients do I need for Marinated Flank Steak Recipe?'): ")

    # Визначаємо тип запиту
    if user_query.lower().startswith("how to cook"):
        recipe_title = user_query.replace("How to cook", "").replace("?", "").strip()
        recipe_json = llm_cook_instructions(recipe_title)
        print("\n" + pretty_print_cook(recipe_json))

    elif user_query.lower().startswith("what ingredients do i need for"):
        recipe_title = user_query.replace("What ingredients do I need for", "").replace("?", "").strip()
        ingredients_json = llm_get_ingredients(recipe_title)
        print("\n=== Ingredients ===")
        print(pretty_print_ingredients(ingredients_json))

    else:
        print("Sorry, I only understand queries like:\n- How to cook X?\n- What ingredients do I need for X?")
