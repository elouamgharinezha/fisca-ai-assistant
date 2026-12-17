# ⚖️ Assistant juridique RAG – Fiscalité marocaine

Assistant conversationnel qui répond aux questions sur la **fiscalité marocaine** (CGI 2026, IR, IS, TVA, taxe professionnelle...) en s'appuyant **uniquement sur les textes officiels**, et qui **cite ses références juridiques** (article, document, page).

Le projet repose sur l'architecture **RAG** (*Retrieval-Augmented Generation*) : les documents fiscaux sont découpés en articles, vectorisés et stockés dans **ChromaDB**. À chaque question, les passages les plus pertinents sont retrouvés puis transmis à un **LLM** (via Groq), qui rédige la réponse.

🌐 **Application en ligne :** https://fisca-ai-assistant.streamlit.app/

---

## ✨ Fonctionnalités

- **Questions-réponses** sur la fiscalité marocaine, avec la référence de chaque information (article, document, page)
- **Références consultables** : les passages utilisés s'affichent sous chaque réponse
- **Ajout de documents** : l'utilisateur peut charger un PDF (30 pages max) et l'interroger avec les textes fiscaux ; le document reste propre à sa session
- **Historique** : « Nouvelle conversation » range la conversation en cours dans le menu, d'où on peut la rouvrir

---

## 🎬 Démonstration vidéo

![Démonstration de Fiscal AI : ajout d'un PDF, questions-réponses avec références, historique des conversations](demo/demo.gif)

La démonstration montre l'ajout du PDF d'une société fictive (Atlas Digital), trois questions avec leurs références juridiques, puis la réouverture d'une conversation depuis l'historique. [Vidéo MP4](demo/demo.mp4)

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
fisca-ai-assistant/
├── Data/                  # Documents fiscaux (PDF) utilisés par l'assistant
├── demo/                  # Vidéo de démonstration (GIF et MP4)
├── index/                 # Index précalculé (vecteurs + passages) chargé par l'app en ligne
├── RAG/                   # Exemple de RAG vu en cours (règlement intérieur)
├── .streamlit/config.toml # Configuration de Streamlit
├── extraction.py          # Étapes 5-6 : extraction du texte + découpage en articles
├── indexation.py          # Étapes 7-8 : embeddings + stockage dans ChromaDB et index/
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
- Python 3.12 ou plus récent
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
python indexation.py     # chunks.json -> chroma_db/ et index/
```
Après un changement dans `Data/`, relancer ces deux commandes puis publier le dossier `index/` sur GitHub.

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
12. **Interface Streamlit** : chat, historique des conversations, ajout de PDF, affichage des références utilisées
13. **Tests** des réponses et des références
14. **Déploiement** sur Streamlit Community Cloud

---

## 👥 Auteurs

- Nezha El Ouamghari
- Asmae El Moukhair
- Yacine El Assouli
- Laila Ait Salm
- Asmae Argane
- Nadia Oubail
