# Assistant RAG sur un règlement intérieur : interface 100 % chat + RAG complet.
# Le code suit les étapes du workflow du RAG vu pendant la présentation :
#   1. Collecte des documents (charger, découper, stocker)
#   2. Réception de la question
#   3. Recherche documentaire
#   4. Génération de la réponse
#   5. Affichage de la réponse
# Installer : pip install streamlit groq llama-parse langchain-text-splitters langchain-community langchain-huggingface sentence-transformers faiss-cpu
# Lancer    : streamlit run assistant_reglement_rag.py --server.fileWatcherType none
# Dossier   : reglement_interieur.pdf (à placer à côté de ce fichier)
import re

import streamlit as st
from groq import Groq
from llama_parse import LlamaParse
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="Assistant du règlement intérieur", page_icon="📄")


# ==============================================================================
# CONFIGURATION
#   Vos clés, le fichier PDF, le LLM et les consignes (prompts)
# ==============================================================================
CLE_GROQ = "cle_groq"
CLE_LLAMAPARSE = "cle_llamaparse"
NOM_PDF = "reglement_interieur.pdf"

MESSAGE_ACCUEIL = "Bonjour, posez-moi vos questions sur le règlement intérieur."

# Le LLM (Groq) et sa consigne : {contexte} sera remplacé par les passages retrouvés à l'étape 3
client = Groq(api_key=CLE_GROQ)
MODELE = "openai/gpt-oss-120b"

INSTRUCTIONS = """Tu es l'assistant du règlement intérieur de l'entreprise.
Tu réponds en français, de façon courte et polie.
Réponds uniquement à partir du contexte ci-dessous.
Si la réponse n'est pas dans le contexte, dis que tu ne sais pas.

Contexte :
{contexte}"""

# La consigne donnée à LlamaParse pour lire le PDF (étape 1a)
PROMPT_LLAMAPARSE = """Tu es un expert en analyse de documents et en redressement de données mal extraites.
Ta mission principale est d'extraire l'intégralité du contenu de ce document (texte, paragraphes, titres) de manière fidèle et structurée au format Markdown.

Attention : Le document peut contenir des tableaux. Le texte qui t'est fourni a été extrait par un outil d'OCR/parsing qui détruit souvent la structure tabulaire originale. Tu ne dois PAS te fier à l'alignement brut fourni.

Lorsque tu identifies des données tabulaires, tu dois impérativement appliquer les règles de correction suivantes avant de générer le tableau Markdown final :

1. PIÈGE DE LA CELLULE HAUT-GAUCHE : Très souvent, la toute première cellule du tableau (en haut à gauche) est vide dans le document original. Le parseur tente par erreur de la remplir en aspirant le texte de la ligne d'en-dessous, ce qui détruit tout l'en-tête. Tu dois forcer la création d'une cellule d'en-tête vide (ou la nommer logiquement, ex: "Catégorie" ou " ") pour maintenir l'alignement exact des autres colonnes de l'en-tête.
2. CORRECTION DES EN-TÊTES : Le parser confond souvent la première ligne de données (les labels des lignes) et l'en-tête de colonne. Sépare clairement la colonne des catégories (labels) de la ligne des en-têtes de colonnes.
3. RÉALIGNEMENT DES VALEURS (LE PLUS IMPORTANT) : À cause de cellules vides dans le document original, le parser a décalé les nombres de manière anarchique (souvent vers la droite, créant de fausses colonnes vides à la fin). Tu dois réassigner chaque nombre à sa colonne logique.
4. COHÉRENCE LOGIQUE : Utilise la cohérence mathématique (totaux, sous-totaux, début + ajouts - retraits = fin) pour replacer les chiffres. Si un chiffre est sous la mauvaise colonne, déplace-le pour que le calcul soit juste.
5. NETTOYAGE : Supprime les colonnes fantômes (vides) générées par erreur à l'extrémité droite du tableau.

Produis un bref résumé des informations clés du tableau juste avant de l'afficher. Restitue la version finale, corrigée et parfaitement alignée du tableau au format Markdown. Extrais le reste du document normalement."""


# ==============================================================================
# ÉTAPE 1 – COLLECTE DES DOCUMENTS
#   1a. Collecte et extraction du contenu (LlamaParse)
#   1b. Découpage du contenu en morceaux (chunks)
#   1c. Vectorisation (embeddings) et stockage dans le vector store (FAISS)
#   Cette étape est faite une seule fois, au démarrage de l'application.
# ==============================================================================
@st.cache_resource(show_spinner="Lecture du document, un instant...")
def collecter_documents():
    # ---- 1a. Collecte : LlamaParse lit le PDF et renvoie du texte Markdown ----
    parseur = LlamaParse(
        api_key=CLE_LLAMAPARSE,
        result_type="markdown",
        num_workers=4,
        ignore_cache=True,
        premium_mode=True,
        verbose=False,
        merge_tables_across_pages_in_markdown=True,
        adaptive_long_table=True,
        compact_markdown_table=True,
        user_prompt=PROMPT_LLAMAPARSE,
    )
    pages = parseur.load_data(NOM_PDF)
    texte_markdown = "\n\n".join(page.text for page in pages)
    texte_markdown = re.sub(r"^\*\*([^*\n]+)\*\*[ \t]*$", r"#### \1", texte_markdown, flags=re.M)

    # ---- 1b. Découpage : un chunk par section (selon les titres du document) ----
    par_titres = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "Titre 1"), ("##", "Titre 2"), ("###", "Titre 3"), ("####", "Titre 4")],
        strip_headers=True,
    )
    sections = par_titres.split_text(texte_markdown)
    chunks = [" > ".join(s.metadata.values()) + "\n" + s.page_content for s in sections]
    if not any(s.metadata for s in sections):             # PDF sans titre : on garde les paragraphes
        chunks = [p for p in texte_markdown.split("\n\n") if p.strip() != ""]

    # ---- 1c. Vectorisation et stockage : chaque chunk devient un vecteur, rangé dans le vector store ----
    modele_embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    return FAISS.from_texts(chunks, modele_embeddings)


# ==============================================================================
# ÉTAPE 3 – RECHERCHE DOCUMENTAIRE (la fonction ; elle est appelée plus bas)
#   La question est vectorisée, puis comparée aux vecteurs du vector store
#   pour retrouver les chunks les plus proches (Top-k).
# ==============================================================================
def recherche_documentaire(question: str, k: int = 6) -> list:
    vector_store = collecter_documents()
    passages = vector_store.similarity_search(question, k=k)
    print("Sections utilisées :", [p.page_content.split("\n")[0] for p in passages])
    return passages


# ==============================================================================
# ÉTAPE 4 – GÉNÉRATION DE LA RÉPONSE (la fonction ; elle est appelée plus bas)
#   La question, l'historique et les chunks retrouvés (Top-k) arrivent dans le LLM, qui produit la réponse.
# ==============================================================================
def generer_reponse(question: str, passages: list) -> str:
    contexte = "\n\n".join(p.page_content for p in passages)
    messages = [{"role": "system", "content": INSTRUCTIONS.format(contexte=contexte)}]   # consigne + chunks retrouvés
    messages += st.session_state.chat_messages[1:-1]      # échanges précédents (sans l'accueil ni la question en cours)
    messages.append({"role": "user", "content": question})                                # la question de l'utilisateur
    reponse = client.chat.completions.create(model=MODELE, messages=messages)
    return reponse.choices[0].message.content


# ==============================================================================
# INTERFACE DE CHAT
#   Mémoire de la conversation, barre latérale et page (uniquement le chat)
# ==============================================================================
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]

with st.sidebar:
    st.header("📄 Règlement intérieur")
    st.caption("Posez vos questions sur le règlement de l'entreprise.")
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.chat_messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
        st.rerun()

st.title("Assistant du règlement intérieur")

collecter_documents()      # ÉTAPE 1 : lecture du PDF, une seule fois, avant la première question

# L'historique de la conversation s'affiche à chaque rafraîchissement de la page
for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==============================================================================
# ÉTAPE 2 – RÉCEPTION DE LA QUESTION
#   On récupère la question de l'utilisateur (Query) dans la zone de saisie.
# ==============================================================================
question = st.chat_input("Écrivez votre message...")

if question:
    st.session_state.chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Je cherche dans le règlement..."):
            # ==============================================================
            # ÉTAPE 3 – RECHERCHE DOCUMENTAIRE
            # ==============================================================
            passages = recherche_documentaire(question)

            # ==============================================================
            # ÉTAPE 4 – GÉNÉRATION DE LA RÉPONSE
            # ==============================================================
            reponse = generer_reponse(question, passages)

        # ==================================================================
        # ÉTAPE 5 – AFFICHAGE DE LA RÉPONSE
        # ==================================================================
        st.markdown(reponse)

    st.session_state.chat_messages.append({"role": "assistant", "content": reponse})