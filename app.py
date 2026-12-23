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
    'Choisis un ou plusieurs CSV (ticket/produit, matrice binaire ou liste)',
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

COLONNES_META = {
    'id', 'achats', 'recence_j', 'panier_dh', 'rachat_30j', 'depense_30j_dh',
    'index', 'unnamed: 0', 'date', 'prix', 'price', 'count', 'total'
}

def lire_csv_auto(f):
    raw = f.read()
    if isinstance(raw, str):
        raw = raw.encode('utf-8-sig')
    for enc in ('utf-8-sig', 'cp1252', 'latin1'):
        for sep in (None, ',', ';', '\t', '|'):
            try:
                d = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=sep, engine='python')
                if d.shape[1] >= 2:
                    return d
            except Exception:
                continue
    return pd.read_csv(io.BytesIO(raw), encoding='latin1')

def extraire_paniers(d, nom_fichier):
    cols = {str(c).strip().lower(): c for c in d.columns}

    ticket_aliases = ('ticket', 'transaction', 'panier', 'order_id', 'invoice', 'id_ticket', 'user_id', 'steamid')
    prod_aliases = ('produit', 'item', 'article', 'jeu', 'game', 'product', 'jeux', 'games', 'tags', 'genres')

    t_col = next((cols[k] for k in ticket_aliases if k in cols), None)
    p_col = next((cols[k] for k in prod_aliases if k in cols), None)

    if t_col and p_col:
        paniers = []
        for _, grp in d.dropna(subset=[t_col, p_col]).groupby(t_col):
            items = set()
            for val in grp[p_col]:
                for part in str(val).replace(';', ',').replace('|', ',').split(','):
                    p_clean = part.strip()
                    if p_clean and p_clean.lower() not in {'nan', 'none', 'null'}:
                        items.add(p_clean)
            if items:
                paniers.append(sorted(items))
        if paniers:
            return paniers, f'{nom_fichier} : transactions ({t_col}, {p_col}).'

    if p_col and not t_col:
        paniers = []
        for val in d[p_col].dropna():
            items = {
                part.strip()
                for part in str(val).replace(';', ',').replace('|', ',').split(',')
                if part.strip() and part.strip().lower() not in {'nan', 'none', 'null'}
            }
            if items:
                paniers.append(sorted(items))
        if paniers:
            return paniers, f'{nom_fichier} : listes par ligne ({p_col}).'

    id_col = cols.get('ticket') or cols.get('id')
    candidats = [c for c in d.columns if str(c).strip().lower() not in COLONNES_META and c != id_col]
    binaires = {}
    for c in candidats:
        serie = d[c]
        if serie.dtype == bool:
            binaires[c] = serie.astype(int)
            continue
        num = pd.to_numeric(serie, errors='coerce')
        vals = set(num.dropna().unique())
        if vals and vals.issubset({0, 1}):
            binaires[c] = num.fillna(0).astype(int)
            continue
        txt = set(serie.dropna().astype(str).str.strip().str.lower().unique())
        if txt and txt.issubset({'0', '1', 'true', 'false', 'oui', 'non', 'yes', 'no'}):
            binaires[c] = serie.astype(str).str.strip().str.lower().isin({'1', 'true', 'oui', 'yes'}).astype(int)

    if binaires:
        paniers = [
            [col for col, s in binaires.items() if s.iloc[i] == 1]
            for i in range(len(d))
        ]
        paniers = [p for p in paniers if p]
        if paniers:
            return paniers, f'{nom_fichier} : matrice binaire ({len(binaires)} articles).'

    return None, f'{nom_fichier} : format non reconnu. Colonnes : {list(d.columns[:10])}'

infos = []
bilan, details = [], {}
for f in fichiers:
    d = lire_csv_auto(f)
    paniers, info = extraire_paniers(d, f.name)
    if paniers is None:
        st.warning(info)
        continue
    infos.append(info)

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

if infos:
    with st.expander(f'Détails de chargement ({len(infos)} jeux)'):
        for msg in infos:
            st.write(f'- {msg}')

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
