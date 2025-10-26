"""
Projet : Analyse des Règles d'Association avec Pondération Multi-Critères (MCDA)
Auteur : Aya Slassi, Bouthaina Tricha
Description :
Ce script applique l'algorithme FP-Growth pour extraire des règles d'association à partir d'un dataset santé.
Plusieurs métriques sont calculées pour évaluer les règles (PS, Zhang, IG, Kappa, etc.).
Une approche MCDA (Multi-Criteria Decision Analysis) est utilisée pour agréger ces métriques en un score global.
Les résultats sont visualisés à travers des graphiques 2D, 3D, radar et histogrammes.
"""

# === Importation des bibliothèques nécessaires ===
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pandas.plotting import parallel_coordinates

# === Chargement et préparation du dataset ===
# Lecture du CSV depuis le chemin local
data = pd.read_csv('C:/Users/aya/Desktop/healthcare-dataset-stroke-data.csv')

# Remplissage des valeurs manquantes (forward fill)
data.fillna(method='ffill', inplace=True)

# Sélection des colonnes catégorielles (object ou bool)
categorical_cols = data.select_dtypes(include=['object', 'bool']).columns.tolist()
dataset = data[categorical_cols]

# Transformation des valeurs pour FP-Growth
# Exemple : "gender_Male"
dataset = dataset.apply(lambda col: col.name + '_' + col.astype(str))

# === Encodage des transactions ===
# Conversion en tableau booléen adapté à FP-Growth
te = TransactionEncoder()
te_ary = te.fit(dataset.values.tolist()).transform(dataset.values.tolist())
df = pd.DataFrame(te_ary, columns=te.columns_)

# === Extraction des itemsets fréquents ===
# Seuil de support minimal = 5%
frequent_itemsets = fpgrowth(df, min_support=0.05, use_colnames=True)
frequent_itemsets.sort_values(by='support', ascending=False, inplace=True)

# === Génération des règles d'association ===
# Seuil de lift minimal = 1.0
rules = association_rules(frequent_itemsets, metric='lift', min_threshold=1.0)

# === Calcul des effectifs pour métriques personnalisées ===
n = len(df)
rules['n_ab'] = (rules['support'] * n).round().astype(int)
rules['n_a'] = (rules['antecedent support'] * n).round().astype(int)
rules['n_b'] = (rules['consequent support'] * n).round().astype(int)
rules['n_ab_'] = rules['n_a'] - rules['n_ab']

# === Calcul des métriques d'intérêt ===

# 1️⃣ Probability Scale (PS)
rules['PS'] = rules['support'] - (rules['antecedent support'] * rules['consequent support'])

# 2️⃣ Zhang Metric
num = rules['support'] - (rules['antecedent support'] * rules['consequent support'])
denom = np.maximum(
    rules['support'] * (1 - rules['consequent support']),
    rules['consequent support'] * (rules['antecedent support'] - rules['support'])
)
rules['Zhang'] = num / denom.replace(0, np.nan)

# 3️⃣ Centered Confidence
rules['CenConf'] = rules['confidence'] - rules['consequent support']

# 4️⃣ Conviction
rules['Conviction'] = (1 - rules['consequent support']) / (1 - rules['confidence'] + 1e-10)

# 5️⃣ Information Gain (IG)
p_ab = rules['support']
p_a = rules['antecedent support']
p_b = rules['consequent support']
rules['IG'] = np.log2(p_ab / (p_a * p_b + 1e-10))

# 6️⃣ Kappa Statistic
p0 = rules['support']
pe = (p_a * p_b + (1 - p_a) * (1 - p_b))
rules['Kappa'] = (p0 - pe) / (1 - pe + 1e-10)

# 7️⃣ Laplace Correction
rules['Laplace'] = (rules['n_ab'] + 1) / (rules['n_a'] + 2)

# 8️⃣ Leverage (identique à PS)
rules['Leverage'] = rules['PS']

# === Pondération des métriques pour MCDA ===
weights = {
    'PS': 0.15,
    'Zhang': 0.15,
    'CenConf': 0.1,
    'Conviction': 0.1,
    'IG': 0.1,
    'Kappa': 0.1,
    'Laplace': 0.1,
    'Leverage': 0.1,
    'lift': 0.1
}

# Normalisation des métriques pour combiner dans MCDA
for metric in weights.keys():
    rules[metric + '_norm'] = (rules[metric] - rules[metric].min()) / (rules[metric].max() - rules[metric].min())

# Calcul du score global MCDA
rules['MCDA_Score'] = sum(rules[metric + '_norm'] * weight for metric, weight in weights.items())
rules.sort_values('MCDA_Score', ascending=False, inplace=True)

# === Visualisation 2D des règles ===
plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=rules,
    x='support',
    y='confidence',
    hue='MCDA_Score',
    size='MCDA_Score',
    sizes=(20, 400),
    palette='viridis',
    alpha=0.5
)
plt.title("Règles d'Association avec Score MCDA")
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.legend(title='Score MCDA', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.show()

# === Affichage des 10 meilleures règles ===
print("\nTop 10 règles selon la méthode MCDA:")
for i, (_, rule) in enumerate(rules.head(10).iterrows(), 1):
    antecedents = ','.join(list(rule['antecedents']))
    consequents = ','.join(list(rule['consequents']))
    print(f"Règle {i} : Si {antecedents} alors {consequents}")
    print(f"Score MCDA : {rule['MCDA_Score']:.4f}")
    print(f"Support : {rule['support']:.2%}  |  Confidence : {rule['confidence']:.2%}")
    print(f"PS: {rule['PS']:.4f}  |  Zhang: {rule['Zhang']:.2f}")
    print(f"CenConf: {rule['CenConf']:.2f} | Conviction: {rule['Conviction']:.2f}\n")

# === Matrice de corrélation entre les métriques ===
metrics = ['PS', 'Zhang', 'CenConf', 'Conviction', 'IG', 'Kappa', 'Laplace', 'lift', 'MCDA_Score']
corr_matrix = rules[metrics].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

plt.figure(figsize=(12, 8))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5,
    vmin=-1,
    vmax=1,
    annot_kws={'size': 8}
)
plt.title('Matrice de Corrélation entre les Métriques', pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# === Profil multidimensionnel des 20 meilleures règles ===
top_20 = rules.head(20).copy()
metrics_norm = [m + '_norm' for m in weights.keys()]

plt.figure(figsize=(16, 8))
parallel_coordinates(
    top_20[metrics_norm + ['MCDA_Score']],
    'MCDA_Score',
    colormap='plasma',
    alpha=0.5
)
plt.title('Profil Multidimensionnel des Top 20 Règles')
plt.ylabel('Valeur Normalisée')
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.legend().remove()
plt.tight_layout()
plt.show()

# === Radar chart pour visualiser le top 5 règles ===
def create_radar_chart(ax, categories, values, title):
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)
    plt.xticks(angles[:-1], categories, color='black', size=10)
    ax.plot(angles, values, color='red', linewidth=2, linestyle='solid')
    ax.fill(angles, values, color='blue', alpha=0.3)
    ax.set_title(title, pad=20, size=12)

unique_rules = rules.drop_duplicates(subset=['MCDA_Score'])
top_5 = unique_rules.sort_values(by='MCDA_Score', ascending=False).head(5)
print("Top 5 règles : \n", top_5[['antecedents', 'consequents', 'MCDA_Score']])

fig = plt.figure(figsize=(24, 14))
for i, (idx, rule) in enumerate(top_5.iterrows(), 1):
    ax = fig.add_subplot(2, 3, i, polar=True)
    values = rule[metrics].astype(float).fillna(0).tolist()
    max_value = max(values) * 1.1 if max(values) > 0 else 1
    ax.set_ylim(0, max_value)
    consequent = list(rule['consequents'])[0] if len(rule['consequents']) > 0 else "—"
    create_radar_chart(ax, metrics, values, f"Règle {i}\n{consequent}")
plt.tight_layout()
plt.show()

# === Histogrammes des métriques ===
plt.figure(figsize=(19, 12))
for i, metric in enumerate(metrics, 1):
    plt.subplot(3, 3, i)
    sns.histplot(
        rules[metric],
        kde=True,
        bins=30,
        color='red',
        edgecolor='navy',
        alpha=0.5,
    )
    plt.title(f"Distribution de {metric}", pad=12)
    plt.xlabel('')
    plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# === Visualisation 3D finale ===
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(
    xs=rules['support'],
    ys=rules['confidence'],
    zs=rules['MCDA_Score'],
    c=rules['lift'],  # couleur = lift
    cmap='plasma',
    s=80 * (rules['Zhang'].abs() + 0.1),  # taille = |Zhang|
    alpha=0.85,
    edgecolor='k',
    linewidth=0.3,
    depthshade=True
)

# Ajustement de la vue 3D
ax.view_init(elev=25, azim=135)

# Axes
ax.set_xlabel('Support', labelpad=12, fontsize=11, color='darkblue')
ax.set_ylabel('Confiance', labelpad=12, fontsize=11, color='darkblue')
ax.set_zlabel('Score MCDA', labelpad=12, fontsize=11, color='darkblue')

# Barre de couleur
cbar = plt.colorbar(sc, pad=0.1, shrink=0.6)
cbar.set_label('Lift', rotation=360, labelpad=18, fontsize=11)

# Titre principal
plt.title(
    "Visualisation 3D des Règles d'Association\n(Couleur = Lift, Taille = |Zhang|)",
    fontsize=14, pad=20, color='navy'
)
plt.tight_layout()
plt.show()
