# ÉTAPE 13 (partie 1) : tester la recherche documentaire sans le LLM
# Lancer : python test_recherche.py
# Pour chaque question, on vérifie que le bon article remonte dans le Top-k.
import chromadb
from sentence_transformers import SentenceTransformer

QUESTIONS = [
    ("Quel est le taux de l'impôt sur les sociétés ?", "Article 19"),
    ("Quel est le taux normal de la TVA ?", "Article 99"),
    ("Quel est le barème de l'impôt sur le revenu ?", "Article 73"),
    ("Quelles sont les exonérations de l'impôt sur les sociétés ?", "Article 6"),
    ("Quelles opérations sont obligatoirement imposables à la TVA ?", "Article 89"),
]

modele = SentenceTransformer("intfloat/multilingual-e5-small")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("fiscalite")

trouves = 0
for question, attendu in QUESTIONS:
    vecteur = modele.encode("query: " + question, normalize_embeddings=True).tolist()
    r = collection.query(query_embeddings=[vecteur], n_results=6)
    articles = [f"{m['article'][:45]} ({m['source']}, p.{m['page']})" for m in r["metadatas"][0]]
    ok = any(m["article"].startswith(attendu + ".") or m["article"].startswith(attendu + " ")
             or m["article"] == attendu for m in r["metadatas"][0])
    trouves += ok
    print(f"\n{'✅' if ok else '❌'} {question}  (attendu : {attendu})")
    for a in articles:
        print("    -", a)

print(f"\nScore : {trouves}/{len(QUESTIONS)} questions avec le bon article dans le Top-6")
