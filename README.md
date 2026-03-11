# Semantic Search API using Sentence Transformers + FastAPI + Supabase

This project provides a simple semantic search API where you can:
store sentences with their embeddings
search similar sentences using cosine similarity
It uses a pretrained sentence-embedding model and stores embeddings in Supabase.

🚀 Features
Add sentences and automatically generate embeddings
Perform semantic search using cosine similarity
Uses FastAPI for REST API
Uses Supabase as the database
Uses Sentence Transformers for embeddings
Returns top-5 most similar sentences.

🧠 Model Used
all-MiniLM-L6-v2 from sentence-transformers

🛠 Tech Stack
Python
FastAPI
SentenceTransformers
Supabase
PyTorch
scikit-learn

dotenv
📂 Project Structure
.
├── main.py
├── .env
└── README.md

⚙️ Environment Setup
Create a .env file in your project root:
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_anon_or_service_key

🗄 Database Table

Create a table in Supabase named:
sentences
Columns:
Column	Type
sentence	text
embeddings	vector

📦 Installation
Create a virtual environment (recommended):
python -m venv venv
source venv/bin/activate
Install dependencies:
pip install fastapi uvicorn sentence-transformers python-dotenv supabase torch scikit-learn

▶️ Run the server
uvicorn main:app --reload
Server will start on:
http://127.0.0.1:8000

📌 API Endpoints
➕ Add a sentence
POST
/add_sentence
Request body:
{
  "sentence": "Machine learning is transforming healthcare"
}
Response:
{
  "message": "Sentence Added Successfully"
}

🔎 Semantic search
GET
/semantic_search/?search=your query here
Example:
/semantic_search/?search=AI in medical field
Response:
[
  {
    "sentence": "Machine learning is transforming healthcare",
    "score": 0.82
  }
]

🧩 How it works (short explanation)
A sentence is converted into a vector embedding using a transformer model.
The embedding is stored in the database.
During search:
the query is converted into an embedding
cosine similarity is calculated between the query and all stored embeddings
Top 5 most similar sentences are returned.

🖼 Screenshots
/screenshots
   ├── add_sentence_api.png
   ├── semantic_search_api.png
   └── supabase_table.png
   
👩‍💻 Author
Sumaiya Jamal
AI & Backend Learning Project
FastAPI + Semantic Search
