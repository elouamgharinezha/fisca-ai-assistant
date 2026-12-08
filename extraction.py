# ÉTAPES 5 et 6 : extraction du texte des PDF + découpage en articles
# Lancer : python extraction.py   ->  produit chunks.json
import json
import re
from pathlib import Path

import pymupdf

# Seuls les PDF placés directement dans Data/ sont lus.
# Les doublons et le CGI 2014 (périmé) ont été rangés dans Data/_non_utilises/.
DOSSIER_DATA = Path(__file__).parent / "Data"

TAILLE_MAX = 1500   # nombre de caractères maximum par chunk
CHEVAUCHEMENT = 200 # caractères répétés entre deux morceaux d'un même article

# Un titre d'article en début de ligne : "Article premier.- Définition", "Article 6 bis.- ...", "Article 2"
#  - "Article" avec majuscule seulement (les renvois "article 247 ci-dessous" sont ignorés)
#  - après le numéro : ".", "-", "–" ou fin de ligne (ignore "Article 6 de la loi de finances...")
MOTIF_ARTICLE = re.compile(
    r"^[ \t]*(Article[ \t]+(?:premier|\d+(?:[ \t]*(?:bis|ter|quater|quinquies|sexies|septies|octies))?)"
    r"[ \t]*\.?\d*[ \t]*(?:[.\-–].*)?)$",
    re.M,
)


def titre_valide(ligne: str) -> bool:
    return "...." not in ligne          # exclut les lignes de la table des matières


def nettoyer_titre(titre: str) -> str:
    titre = re.sub(r"(?<=[a-zé])\d+", "", titre)   # retire les appels de note collés au texte ("préférentiel1210")
    return re.sub(r"\s+", " ", titre).strip()[:90]


# ------------------------------------------------------------------
# ÉTAPE 5 : extraction du texte, page par page
# ------------------------------------------------------------------
def extraire_pdf(chemin: Path) -> list[tuple[int, str]]:
    with pymupdf.open(chemin) as doc:
        return [(num + 1, page.get_text()) for num, page in enumerate(doc)]


def nettoyer(texte: str) -> str:
    texte = texte.replace(" ", " ")
    texte = re.sub(r"(?m)^\s*CODE GÉNÉRAL DES IMPÔTS\s*$", "", texte)  # en-tête répété sur chaque page
    texte = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", texte)                     # numéros de page isolés
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip()


# ------------------------------------------------------------------
# ÉTAPE 6 : découpage en articles
# ------------------------------------------------------------------
def decouper_en_articles(nom_doc: str, pages: list[tuple[int, str]]) -> list[dict]:
    """Un chunk = un article (avec le numéro de la page où il commence)."""
    articles, courant = [], None
    for num_page, texte in pages:
        position = 0
        for titre in MOTIF_ARTICLE.finditer(texte):
            if not titre_valide(titre.group(1)):
                continue
            if courant:
                courant["texte"] += texte[position:titre.start()]
                articles.append(courant)
            courant = {"source": nom_doc, "article": nettoyer_titre(titre.group(1)), "page": num_page, "texte": ""}
            position = titre.start()
        if courant:
            courant["texte"] += texte[position:]
    if courant:
        articles.append(courant)
    return articles


def decouper_en_pages(nom_doc: str, pages: list[tuple[int, str]]) -> list[dict]:
    """Pour les guides sans articles : un chunk par page."""
    return [{"source": nom_doc, "article": f"page {p}", "page": p, "texte": t} for p, t in pages if t.strip()]


def couper_si_trop_long(chunk: dict) -> list[dict]:
    """Un article trop long est coupé en morceaux ; chaque morceau garde le titre de l'article."""
    texte = nettoyer(chunk["texte"])
    if len(texte) <= TAILLE_MAX:
        return [{**chunk, "texte": texte}]
    morceaux, debut = [], 0
    while debut < len(texte):
        fin = debut + TAILLE_MAX
        if fin < len(texte):                     # on coupe de préférence à la fin d'une ligne
            coupure = texte.rfind("\n", debut + TAILLE_MAX // 2, fin)
            fin = coupure if coupure != -1 else fin
        morceau = texte[debut:fin]
        if debut > 0:
            morceau = f"{chunk['article']} (suite)\n{morceau}"
        morceaux.append({**chunk, "texte": morceau})
        if fin >= len(texte):
            break
        debut = fin - CHEVAUCHEMENT
    return morceaux


def main():
    tous_les_chunks = []
    for pdf in sorted(DOSSIER_DATA.glob("*.pdf")):
        pages = extraire_pdf(pdf)
        chunks = decouper_en_articles(pdf.name, pages)
        mode = "articles"
        if len(chunks) < 5:                       # document sans articles (guide, note...)
            chunks, mode = decouper_en_pages(pdf.name, pages), "pages"
        chunks = [m for c in chunks for m in couper_si_trop_long(c) if m["texte"].strip()]
        print(f"  {pdf.name}: {len(pages)} pages -> {len(chunks)} chunks (découpage par {mode})")
        tous_les_chunks += chunks

    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(tous_les_chunks, f, ensure_ascii=False, indent=1)
    print(f"\nTotal : {len(tous_les_chunks)} chunks enregistrés dans chunks.json")


if __name__ == "__main__":
    main()
