# Recipe Assistant Project

This project demonstrates the creation of a recipe assistant using embeddings, FAISS vector search, and a local LLM (via Ollama). The project is structured to incrementally build functionality from basic data exploration to full Retrieval-Augmented Generation (RAG) capabilities.

---

## 1. test_data.ipynb

**Goal:** Demonstrate understanding of the dataset and perform basic information retrieval *without* using LLMs.

**Main tasks:**

1. **Dataset Loading and Exploration**
   - Load the dataset (`recipes.csv`) into a Pandas DataFrame.
   - Display the first 5 rows.
   - Count the total number of recipes in the dataset.

2. **Ingredient Search**
   - Function: `find_recipes_by_ingredient(ingredient_name: str)`
   - Returns a list of recipe titles containing the specified ingredient (case-insensitive).

3. **Recipe Information Retrieval**
   - Function: `get_recipe_details(recipe_title: str)`
   - Returns a dictionary with ingredients, NER, and recipe instructions.
   - Handles cases where the recipe title is not found.

This notebook allowed us to explore the dataset and plan next steps for embedding and LLM integration.

---

## 2. LLM.py

**Goal:** Use a local LLM to answer questions about recipes.

**Main tasks:**

1. **Choose an LLM**
   - We use a **local instance of Mistral via Ollama**.
   - **Reasoning:**
     - Free, no need to pay for API access (unlike OpenAI's API with $5/month).
     - Fully local, useful for testing tasks.
     - Limitation: Can be slow, especially with larger prompts.

2. **Prompt Design**
   - **"How to cook X?"**
     - Template ensures LLM returns structured output with fields: `title` and `recipe`.
   - **"What ingredients do I need for X?"**
     - Template ensures LLM returns structured output with fields: `title` and `ingredients`.

**Note:** Ollama is chosen for being cost-free and easy to run locally, but the main limitation is execution speed.

---

## 3. RAG_addition.py

**Goal:** Implement Retrieval-Augmented Generation (RAG) for more intelligent recipe queries.

**Workflow:**

1. **Embedding Model**
   - `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings).
   - Converts recipes and user queries into vector representations.

2. **Vector Store (FAISS)**
   - Stores embeddings for fast similarity search.
   - Retrieves top-k relevant recipes for a given user query.

3. **RAG Implementation**
   - **"I have ingredients A, B, C. What can I cook?"**
     - Embeds user's ingredients.
     - Searches FAISS for top-k similar recipes.
     - Constructs a prompt for the LLM with retrieved recipes and ingredients.
     - LLM suggests recipes that can be made with provided ingredients.

   - **"How can I cook XYZ?" / "What ingredients do I need to cook XYZ?"**
     - Retrieves the recipe from FAISS by title.
     - Injects retrieved recipe info into LLM prompt.
     - LLM answers using the provided factual context.

**Notes:**
- Main limitation: The process can be quite slow, especially when embedding or calling the local LLM.
- Strength: Provides a fully functional RAG pipeline for recipe recommendation and instructions.

---

## 4. Usage
1.**Create a Python environment** (optional but recommended):
- **Using conda:**
    ```bash
    conda create -n recipe_env python=3.11 -y
    conda activate recipe_env
    ```

- **Using venv:**
    ```bash
    python -m venv recipe_env
    ```
    - **Windows:**  
    ```bash
    recipe_env\Scripts\activate
    ```
    - **macOS/Linux:**  
    ```bash
    source recipe_env/bin/activate
    ```

2. Install dependencies:
```bash
pip install -r requirements.txt
