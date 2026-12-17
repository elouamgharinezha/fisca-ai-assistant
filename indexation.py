# ÉTAPES 7 et 8 : génération des embeddings + stockage des vecteurs dans ChromaDB
# Lancer : python indexation.py   (à faire une seule fois, après extraction.py)
import json
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

# Modèle multilingue (français OK) qui accepte des textes longs (512 tokens).
# Particularité des modèles "e5" : préfixer les documents par "passage: " et les questions par "query: ".
NOM_MODELE = "intfloat/multilingual-e5-small"
DOSSIER_CHROMA = "chroma_db"
NOM_COLLECTION = "fiscalite"
DOSSIER_INDEX = Path("index")


def main():
    with open("chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"{len(chunks)} chunks à vectoriser")

    # ---------------- ÉTAPE 7 : embeddings ----------------
    modele = SentenceTransformer(NOM_MODELE)
    textes = ["passage: " + c["texte"] for c in chunks]
    vecteurs = modele.encode(textes, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

    # ---------------- ÉTAPE 8 : stockage dans ChromaDB ----------------
    client = chromadb.PersistentClient(path=DOSSIER_CHROMA)
    try:
        client.delete_collection(NOM_COLLECTION)     # on repart de zéro à chaque indexation
    except Exception:
        pass
    collection = client.create_collection(NOM_COLLECTION, metadata={"hnsw:space": "cosine"})

    lot = 500
    for i in range(0, len(chunks), lot):
        partie = chunks[i:i + lot]
        collection.add(
            ids=[f"chunk-{i + j}" for j in range(len(partie))],
            documents=[c["texte"] for c in partie],
            embeddings=vecteurs[i:i + lot].tolist(),
            metadatas=[{"source": c["source"], "article": c["article"], "page": c["page"]} for c in partie],
        )
    print(f"{collection.count()} vecteurs stockés dans {DOSSIER_CHROMA}/")

    # Copie légère de l'index (versionnée dans Git) : l'app en ligne la charge
    # directement, sans recalculer les embeddings (évite le "throttle" CPU de Streamlit Cloud).
    DOSSIER_INDEX.mkdir(exist_ok=True)
    np.save(DOSSIER_INDEX / "vecteurs.npy", vecteurs.astype(np.float32))
    with open(DOSSIER_INDEX / "passages.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print(f"Index exporté dans {DOSSIER_INDEX}/ (à committer)")


if __name__ == "__main__":
    main()
