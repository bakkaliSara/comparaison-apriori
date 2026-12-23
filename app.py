import io
import time
from pathlib import Path
import pandas as pd
import streamlit as st
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

st.set_page_config(page_title='Apriori vs FP-Growth', layout='wide')
st.title('Comparaison Apriori / FP-Growth')

sup = st.sidebar.slider('Support minimal', 0.05, 0.50, 0.10, 0.01)
longueur = st.sidebar.slider('Longueur maximale', 2, 5, 3)
conf = st.sidebar.slider('Confiance minimale', 0.10, 0.95, 0.40, 0.05)

fichiers = st.file_uploader(
    'Choisis un ou plusieurs CSV (colonnes ticket, produit ou matrice binaire)',
    type='csv',
    accept_multiple_files=True,
)
if not fichiers:
    fichiers = []
    for p in sorted(Path(__file__).parent.glob('*.csv')):
        contenu = io.BytesIO(p.read_bytes())
        contenu.name = p.name
        fichiers.append(contenu)
if not fichiers:
    st.stop()

COLONNES_META = {'id', 'achats', 'recence_j', 'panier_dh', 'rachat_30j', 'depense_30j_dh'}

def extraire_paniers(d, nom_fichier):
    if {'ticket', 'produit'} <= set(d.columns):
        return d.groupby('ticket')['produit'].apply(lambda s: list(set(s.dropna()))).tolist(), None
    id_col = 'ticket' if 'ticket' in d.columns else ('id' if 'id' in d.columns else None)
    candidats = [c for c in d.columns if c not in COLONNES_META and c != id_col]
    if id_col and candidats:
        binaires = {}
        for c in candidats:
            s = pd.to_numeric(d[c], errors='coerce')
            if s.notna().any() and set(s.dropna().unique()).issubset({0, 1}):
                binaires[c] = s.fillna(0).astype(int)
        if binaires:
            paniers = []
            ids = d[id_col].tolist()
            for i in range(len(d)):
                items = [col for col, serie in binaires.items() if serie.iloc[i] == 1]
                if items:
                    paniers.append(items)
            return paniers, f'{nom_fichier} : converti en matrice binaire ({len(binaires)} articles).'
    return None, f'{nom_fichier} : format non reconnu (ticket/produit ou colonnes binaires 0/1).'

bilan, details = [], {}
for f in fichiers:
    d = pd.read_csv(f, encoding='utf-8-sig')
    paniers, info = extraire_paniers(d, f.name)
    if paniers is None:
        st.warning(info)
        continue
    if info:
        st.caption(info)
    if not paniers:
        st.warning(f'{f.name} : aucun panier non vide.')
        continue
    te = TransactionEncoder()
    X = pd.DataFrame(te.fit_transform(paniers), columns=te.columns_)

    motifs, temps = {}, {}
    for nom, algo in [('Apriori', apriori), ('FP-Growth', fpgrowth)]:
        durees = []
        for _ in range(5):
            t0 = time.perf_counter()
            motifs[nom] = algo(X, min_support=sup, max_len=longueur, use_colnames=True)
            durees.append(time.perf_counter() - t0)
        temps[nom] = round(sorted(durees)[2] * 1000, 2)

    a, b = motifs['Apriori'], motifs['FP-Growth']
    pareil = dict(zip(a.itemsets, a.support.round(8))) == dict(zip(b.itemsets, b.support.round(8)))
    r = (
        association_rules(a, num_itemsets=len(X), metric='confidence', min_threshold=conf)
        if len(a)
        else pd.DataFrame()
    )
    nom_jeu = f.name.removesuffix('.csv')
    bilan.append({
        'Jeu': nom_jeu,
        'Tickets': len(X),
        'Motifs': len(a),
        'Règles': len(r),
        'Apriori (ms)': temps['Apriori'],
        'FP-Growth (ms)': temps['FP-Growth'],
        'Identiques': 'Oui' if pareil else 'Non',
    })
    details[nom_jeu] = r

if not bilan:
    st.stop()

tableau = pd.DataFrame(bilan).set_index('Jeu')
st.dataframe(tableau, width='stretch')
st.subheader('Temps d’exécution (ms)')
st.bar_chart(tableau[['Apriori (ms)', 'FP-Growth (ms)']], stack=False)

st.subheader('Règles d’un jeu')
choix = st.selectbox('Jeu', list(details))
r = details[choix]
if r.empty:
    st.info('Aucune règle avec ces seuils.')
else:
    r = r.sort_values('lift', ascending=False)
    for col in ['antecedents', 'consequents']:
        r[col] = r[col].apply(lambda s: ', '.join(sorted(s)))
    st.dataframe(
        r[['antecedents', 'consequents', 'support', 'confidence', 'lift']],
        hide_index=True,
        width='stretch',
    )
