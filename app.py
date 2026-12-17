# ÉTAPES 9 à 12 : recherche documentaire + LLM + prompt juridique + interface Streamlit
# Lancer : python -m streamlit run app.py --server.fileWatcherType none
import json
import os

import chromadb
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Assistant fiscal marocain", page_icon="⚖️")

# Version "clean" : on masque les icônes de la barre du haut (Share, étoile, GitHub, menu),
# en gardant le bouton qui rouvre la barre latérale.
st.markdown(
    """<style>
    [data-testid="stToolbarActions"], [data-testid="stHeaderActionElements"],
    [data-testid="stMainMenu"], [data-testid="stAppDeployButton"] {display: none !important;}
    [data-testid="stHeader"] {background: transparent !important;}
    </style>""",
    unsafe_allow_html=True,
)

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# La clé Groq est lue dans le fichier .env (ligne : GROQ_API_KEY=gsk_...)
load_dotenv(override=True)   # relu à chaque rafraîchissement de la page
CLE_GROQ = os.environ.get("GROQ_API_KEY", "")
if not CLE_GROQ:              # en ligne (Streamlit Cloud) : la clé est dans Settings > Secrets
    try:
        CLE_GROQ = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        CLE_GROQ = ""

NOM_MODELE_EMBEDDINGS = "intfloat/multilingual-e5-small"   # le même que dans indexation.py
DOSSIER_CHROMA = "chroma_db"
DOSSIER_INDEX = "index"                                     # index précalculé, versionné (voir indexation.py)
NOM_COLLECTION = "fiscalite"
MODELE_LLM = "openai/gpt-oss-120b"                          # modèle servi par Groq
NB_PASSAGES = 6                                             # Top-k
NB_PASSAGES_AJOUTES = 3                                     # passages pris dans les documents ajoutés
MAX_PAGES_AJOUT = 30                                        # limite par PDF ajouté (CPU limité en ligne)

MESSAGE_ACCUEIL = "Bonjour, je réponds à vos questions sur la fiscalité marocaine (CGI 2026, IR, IS, TVA, ...)."

# ==============================================================================
# ÉTAPE 11 : PROMPT JURIDIQUE
# ==============================================================================
INSTRUCTIONS = """Tu es un assistant juridique spécialisé en fiscalité marocaine.
Tu réponds en français, de façon claire et structurée.

Règles à respecter strictement :
1. Réponds UNIQUEMENT à partir des extraits fournis ci-dessous. N'utilise pas tes connaissances personnelles.
2. Chaque affirmation (taux, montant, condition, délai) doit être suivie de sa référence entre parenthèses,
   au format : (Article X – nom du document, p. N).
3. N'invente jamais un taux, un montant ou un numéro d'article.
4. Si les extraits ne permettent pas de répondre, dis : « Je ne trouve pas cette information dans les documents fournis. »
5. Si plusieurs textes se contredisent, privilégie le Code Général des Impôts 2026 et signale la différence.
6. Termine par : « Cette réponse est fournie à titre informatif et ne remplace pas l'avis d'un professionnel. »

Extraits des textes fiscaux :
{contexte}"""


# ==============================================================================
# CHARGEMENT (une seule fois) : modèle d'embeddings + base ChromaDB
# ==============================================================================
@st.cache_resource(show_spinner="Chargement de la base documentaire (la première fois, l'indexation prend quelques minutes)...")
def charger_ressources():
    modele = SentenceTransformer(NOM_MODELE_EMBEDDINGS)
    if not os.path.isdir(DOSSIER_CHROMA) and os.path.exists(os.path.join(DOSSIER_INDEX, "vecteurs.npy")):
        # En ligne : on charge l'index précalculé (index/), sans recalculer les embeddings
        with open(os.path.join(DOSSIER_INDEX, "passages.json"), encoding="utf-8") as f:
            chunks = json.load(f)
        vecteurs = np.load(os.path.join(DOSSIER_INDEX, "vecteurs.npy"))
        collection = chromadb.EphemeralClient().get_or_create_collection(
            NOM_COLLECTION, metadata={"hnsw:space": "cosine"})
        if collection.count() == 0:
            for i in range(0, len(chunks), 500):
                partie = chunks[i:i + 500]
                collection.add(
                    ids=[f"chunk-{i + j}" for j in range(len(partie))],
                    documents=[c["texte"] for c in partie],
                    embeddings=vecteurs[i:i + 500].tolist(),
                    metadatas=[{"source": c["source"], "article": c["article"], "page": c["page"]} for c in partie],
                )
        return modele, collection

    client = chromadb.PersistentClient(path=DOSSIER_CHROMA)
    try:
        collection = client.get_collection(NOM_COLLECTION)
        vide = collection.count() == 0
    except Exception:
        vide = True
    if vide:   # base absente : on la construit (extraction + embeddings)
        import extraction
        import indexation
        extraction.main()
        indexation.main()
        collection = client.get_collection(NOM_COLLECTION)
    return modele, collection


# ==============================================================================
# ÉTAPE 9 : RECHERCHE DOCUMENTAIRE
#   La question est vectorisée puis comparée aux vecteurs stockés -> Top-k passages
# ==============================================================================
def recherche_documentaire(question: str, k: int = NB_PASSAGES) -> list[dict]:
    modele, collection = charger_ressources()
    vecteur = modele.encode("query: " + question, normalize_embeddings=True)
    r = collection.query(query_embeddings=[vecteur.tolist()], n_results=k)
    passages = [
        {"texte": doc, **meta, "score": 1 - dist}
        for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]
    # Documents ajoutés par l'utilisateur (propres à sa session) : on ajoute leurs meilleurs passages
    ajoutes = st.session_state.get("passages_ajoutes", [])
    if ajoutes:
        scores = np.stack([p["vecteur"] for p in ajoutes]) @ vecteur
        meilleurs = np.argsort(-scores)[:NB_PASSAGES_AJOUTES]
        passages += [{**{c: v for c, v in ajoutes[i].items() if c != "vecteur"}, "score": float(scores[i])}
                     for i in meilleurs]
    return sorted(passages, key=lambda p: p["score"], reverse=True)


def ajouter_document(nom: str, contenu: bytes) -> int:
    """Découpe un PDF envoyé par l'utilisateur, le vectorise et le garde dans la session."""
    import pymupdf
    import extraction
    modele, _ = charger_ressources()
    with pymupdf.open(stream=contenu, filetype="pdf") as doc:
        pages = [(num + 1, page.get_text()) for num, page in enumerate(doc) if num < MAX_PAGES_AJOUT]
    chunks = extraction.decouper_en_articles(nom, pages)
    if len(chunks) < 5:
        chunks = extraction.decouper_en_pages(nom, pages)
    chunks = [m for c in chunks for m in extraction.couper_si_trop_long(c) if m["texte"].strip()]
    if not chunks:
        return 0
    vecteurs = modele.encode(["passage: " + c["texte"] for c in chunks], batch_size=16, normalize_embeddings=True)
    st.session_state.passages_ajoutes += [{**c, "vecteur": v} for c, v in zip(chunks, vecteurs)]
    return len(chunks)


# ==============================================================================
# ÉTAPE 10 : CONNEXION AU LLM (Groq) et génération de la réponse
# ==============================================================================
def generer_reponse(question: str, passages: list[dict]) -> str:
    contexte = "\n\n---\n\n".join(
        f"[{p['article']} – {p['source']}, p. {p['page']}]\n{p['texte']}" for p in passages
    )
    messages = [{"role": "system", "content": INSTRUCTIONS.format(contexte=contexte)}]
    # Mémoire courte : les 2 derniers échanges, raccourcis (limite de tokens par minute de Groq)
    messages += [{"role": m["role"], "content": m["content"][:1500]} for m in st.session_state.messages[1:-1][-4:]]
    messages.append({"role": "user", "content": question})
    try:
        reponse = Groq(api_key=CLE_GROQ).chat.completions.create(model=MODELE_LLM, messages=messages, temperature=0.1)
    except RateLimitError:
        return ("⏳ Trop de questions en peu de temps : la limite du service d'IA est atteinte. "
                "Patientez une minute puis reposez votre question.")
    return reponse.choices[0].message.content


# ==============================================================================
# ÉTAPE 12 : INTERFACE STREAMLIT
# ==============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]
if "passages_ajoutes" not in st.session_state:
    st.session_state.passages_ajoutes = []
    st.session_state.fichiers_ajoutes = {}
if "historique" not in st.session_state:
    st.session_state.historique = {}      # id -> {"titre": ..., "messages": [...]}
    st.session_state.conv_id = 0


def sauvegarder_conversation():
    """Range la conversation en cours dans l'historique (si elle contient au moins une question)."""
    questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    if questions:
        titre = questions[0] if len(questions[0]) <= 45 else questions[0][:45] + "…"
        st.session_state.historique[st.session_state.conv_id] = {
            "titre": titre, "messages": list(st.session_state.messages)}


def nouvelle_conversation():
    sauvegarder_conversation()
    st.session_state.conv_id = max([st.session_state.conv_id, *st.session_state.historique]) + 1
    st.session_state.messages = [{"role": "assistant", "content": MESSAGE_ACCUEIL}]


def ouvrir_conversation(conv_id):
    sauvegarder_conversation()
    st.session_state.conv_id = conv_id
    st.session_state.messages = list(st.session_state.historique[conv_id]["messages"])


with st.sidebar:
    st.header("⚖️ Assistant fiscal")
    st.caption("Sources : CGI 2026, Loi de finances (BO 7465 bis), guides IR, IS, TVA, TP.")
    st.button("➕ Nouvelle conversation", use_container_width=True, on_click=nouvelle_conversation)

    st.subheader("🕘 Historique")
    if not st.session_state.historique:
        st.caption("Aucune conversation enregistrée.")
    for conv_id in sorted(st.session_state.historique, reverse=True):     # la plus récente en haut
        conv = st.session_state.historique[conv_id]
        st.button(("▶ " if conv_id == st.session_state.conv_id else "") + conv["titre"],
                  key=f"conv-{conv_id}", use_container_width=True,
                  on_click=ouvrir_conversation, args=(conv_id,))

    st.divider()
    st.subheader("📄 Ajouter un document")
    fichiers = st.file_uploader("PDF à interroger", type="pdf", accept_multiple_files=True,
                                help=f"Le document est utilisé seulement dans votre session ({MAX_PAGES_AJOUT} pages max).")
    for fichier in fichiers or []:
        if fichier.name not in st.session_state.fichiers_ajoutes:
            with st.spinner(f"Lecture de {fichier.name}..."):
                st.session_state.fichiers_ajoutes[fichier.name] = ajouter_document(fichier.name, fichier.getvalue())
    for nom, nb in st.session_state.fichiers_ajoutes.items():
        if nb:
            st.success(f"{nom} : {nb} passages ajoutés")
        else:
            st.warning(f"{nom} : aucun texte lisible (PDF scanné ?)")

st.title("Assistant juridique – Fiscalité marocaine")

if not CLE_GROQ or CLE_GROQ.startswith("colle"):
    st.error("Clé API Groq manquante : en local, mettez GROQ_API_KEY=... dans le fichier .env ; "
             "sur Streamlit Cloud, ajoutez GROQ_API_KEY dans Settings > Secrets. Puis rafraîchissez (F5).")
    st.stop()

charger_ressources()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Posez votre question fiscale...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les textes fiscaux..."):
            passages = recherche_documentaire(question)
            reponse = generer_reponse(question, passages)
        st.markdown(reponse)
        # ÉTAPE 13 (aide au test) : on affiche les passages utilisés pour vérifier les références
        with st.expander("📚 Références juridiques utilisées"):
            for p in passages:
                st.markdown(f"**{p['article']}** — {p['source']}, page {p['page']} (similarité {p['score']:.2f})")
                st.caption(p["texte"][:400] + "...")
    st.session_state.messages.append({"role": "assistant", "content": reponse})
