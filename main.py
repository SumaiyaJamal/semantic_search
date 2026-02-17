from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from supabase import create_client, Client
from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
import torch
import os
import json

#db connection
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)


app= FastAPI(debug=True)
class SentenceRequest(BaseModel):
    sentence: str

model = SentenceTransformer("all-MiniLM-L6-v2")

@app.post('/add_sentence')
def add_sentense_api(request: SentenceRequest):
    try:
        sentence = request.sentence
        add_sentense(sentence)
        return {"message":"Sentence Added Successfully"}
    except Exception as e:
        raise HttpException(status_code= status.HTTP_404_NOT_FOUND, detail=f"{e}")

@app.get('/semantic_search/')
def semantic_search_api(search: str):
    results = semantic_search(search)
    return results

    
def semantic_search(search):
    query_embeddings = model.encode(search,convert_to_tensor=True)
    response = supabase.table("sentences").select("sentence, embeddings").execute()
    data = response.data
    if not data:
        raise HttpException(status_code= status.HTTP_404, detail ="No sentence Found!")
    # Extract embeddings from DB and make sure each number is float
    db_embeddings = [
        #convert to python object so its converting
        json.loads(item["embeddings"])
        if isinstance(item["embeddings"], str)
        else item["embeddings"]
        for item in data
    ]
    #converts this list into a PyTorch tensor, which is a multi-dimensional array optimized for math operations.
    db_embeddings_tensor = torch.tensor(db_embeddings)
    
    # Compute similarity: detach query tensor from gradient, 
    # convert both query and DB embeddings to NumPy arrays for sklearn, 
    # reshape query to 2D, calculate cosine similarity with all DB embeddings, 
    # then flatten to 1D array of similarity scores.
    similarity_scores = cosine_similarity(
        query_embeddings.detach().numpy().reshape(1, -1),
        db_embeddings_tensor.detach().numpy()
    ).flatten()
    
    # Pair each sentence with its similarity score by creating a 
    # dictionary {"sentence": ..., "score": ...} for every item 
    # in the database; the list comprehension builds a list of 
    # these dictionaries.
    #list comprehension
    results = [
        {"sentence": data[i]["sentence"], "score": float(similarity_scores[i])}
        for i in range(len(data))
    ]
    # sort by similarity
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:5]  # top 5 results

def add_sentense(sentence):
    embedding = model.encode(sentence,convert_to_tensor=True)
    supabase.table("sentences").insert({
            "sentence": sentence,                  
            "embeddings": embedding.tolist()
        }).execute()
    

