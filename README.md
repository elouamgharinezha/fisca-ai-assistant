# ⚖️ Assistant juridique RAG – Fiscalité marocaine

Assistant conversationnel qui répond aux questions sur la **fiscalité marocaine** (CGI 2026, IR, IS, TVA, taxe professionnelle...) en s'appuyant **uniquement sur les textes officiels**, et qui **cite ses références juridiques** (article, document, page).

Le projet repose sur l'architecture **RAG** (*Retrieval-Augmented Generation*) : les documents fiscaux sont découpés en articles, vectorisés et stockés dans **ChromaDB**. À chaque question, les passages les plus pertinents sont retrouvés puis transmis à un **LLM** (via Groq), qui rédige la réponse.

---

## 🎬 Démonstration vidéo


https://github.com/user-attachments/assets/8fb3f6ed-dc64-4116-88f0-7bb9f4f01ebc




---





## 🧭 Architecture du RAG

```
                ┌───────────────────── INDEXATION (une seule fois) ─────────────────────┐
  PDF fiscaux ──► Extraction (PyMuPDF) ──► Découpage par article ──► Embeddings (e5) ──► ChromaDB
                └───────────────────────────────────────────────────────────────────────┘

                ┌───────────────────────── À CHAQUE QUESTION ───────────────────────────┐
  Question ──► Embedding ──► Recherche Top-6 dans ChromaDB ──► Prompt juridique + passages
                                                                          │
                                       Réponse + références ◄── LLM (Groq)
                └───────────────────────────────────────────────────────────────────────┘
```

---

## 🗂️ Structure du projet

```
Exercice/
├── Data/                  # Documents fiscaux (PDF) utilisés par l'assistant
│   └── _non_utilises/     # Doublons et CGI 2014 (périmé), ignorés
├── RAG/                   # Exemple de RAG vu en cours (règlement intérieur)
├── extraction.py          # Étapes 5-6 : extraction du texte + découpage en articles
├── indexation.py          # Étapes 7-8 : embeddings + stockage dans ChromaDB
├── app.py                 # Étapes 9-12 : recherche, LLM, prompt juridique, interface
├── test_recherche.py      # Étape 13 : test de la recherche documentaire
├── requirements.txt       # Bibliothèques Python
├── .env                   # Clé API Groq (non publiée sur GitHub)
└── .gitignore
```

---

## 📚 Documents utilisés

| Document | Contenu | Découpage |
|----------|---------|-----------|
| `CGI+2026+FR.pdf` | Code Général des Impôts 2026 (775 pages) | par article |
| `BO_7465-bis_fr.pdf` | Bulletin Officiel – Loi de finances | par article |
| `IR+-Modifié.pdf` | Guide de l'impôt sur le revenu | par page |
| `impot+sur+societe.pdf` | Guide de l'impôt sur les sociétés | par page |
| `NOUVEAU+GUIDE+DE+LA+TVA.pdf` | Guide de la TVA | par page |
| `TP+VF.pdf` | Taxe professionnelle | par page |
| `DE.pdf` | Droits d'enregistrement | par page |
| `DIF_Bourse_des_valeurs_de_Casablanca_FR.pdf` | Fiscalité de la Bourse de Casablanca | par page |

**Résultat :** 1 704 chunks, dont 402 articles distincts pour le CGI 2026.

---

## 🛠️ Technologies

| Étape | Outil |
|-------|-------|
| Extraction des PDF | [PyMuPDF](https://pymupdf.readthedocs.io/) |
| Embeddings | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (sentence-transformers) |
| Base vectorielle | [ChromaDB](https://www.trychroma.com/) |
| LLM | `openai/gpt-oss-120b` via [Groq](https://console.groq.com/) |
| Interface | [Streamlit](https://streamlit.io/) |

---

## 🚀 Installation et lancement

### 1. Prérequis
- Python 3.12
- Une clé API Groq gratuite : https://console.groq.com/keys

### 2. Installer les bibliothèques
```bash
pip install -r requirements.txt
```

### 3. Configurer la clé API
Créer un fichier `.env` à la racine du projet :
```
GROQ_API_KEY=gsk_votre_cle_ici
```

### 4. Construire la base documentaire (une seule fois)
```bash
python extraction.py     # PDF -> chunks.json
python indexation.py     # chunks.json -> chroma_db/
```

### 5. Lancer l'application
```bash
python -m streamlit run app.py --server.fileWatcherType none
```
L'application s'ouvre sur http://localhost:8501.

---

## 🔍 Étapes de développement

1. **Installation** de Python et VS Code
2. **Création** du dossier du projet
3. **Installation** des bibliothèques
4. **Collecte** des documents fiscaux (les doublons et le CGI 2014 ont été écartés)
5. **Extraction** du texte des PDF avec PyMuPDF (page par page, avec suppression des en-têtes et des numéros de page)
6. **Découpage** en articles grâce à une expression régulière (`Article 19.- Taux d'imposition`, `Article 6 bis`...). Les articles longs sont redécoupés en morceaux de 1 500 caractères (avec chevauchement), chacun gardant le titre de son article.
7. **Embeddings** avec le modèle multilingue e5 (préfixes `passage:` / `query:`)
8. **Stockage** des vecteurs et des métadonnées (source, article, page) dans ChromaDB
9. **Recherche documentaire** : les 6 passages les plus proches de la question (similarité cosinus)
10. **Connexion au LLM** via l'API Groq
11. **Prompt juridique** : réponse uniquement à partir des extraits, citation obligatoire `(Article X – document, p. N)`, refus si l'information est absente, avertissement final
12. **Interface Streamlit** : chat, historique, affichage des références utilisées
13. **Tests** des réponses et des références (voir ci-dessous)


---

## 👤 Auteurs

**Elouamghari Nezha** – *Formation / Module*
<!-- Ajoutez vos liens : LinkedIn, GitHub... -->
