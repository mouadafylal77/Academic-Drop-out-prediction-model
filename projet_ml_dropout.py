# %% [markdown]
# # Projet de Fin de Module : Prédiction du Décrochage et Réussite Académique
# **Dataset :** UCI "Predict Students' Dropout and Academic Success" (ID 697)  
# **Auteur :** Projet Universitaire Machine Learning  
# **Objectif :** Analyser les facteurs déterminants du statut académique (*Dropout*, *Enrolled*, *Graduate*), 
# sélectionner les variables prédictives via un Arbre de Décision codé *from scratch* (NumPy / Pandas), 
# comparer deux modèles de classification supervisée (**Régression Logistique** vs **SVM**), 
# et découvrir des profils types par partitionnement non supervisé (**K-Means**).

# %% [markdown]
# ## Section 1 : Chargement & Exploration Rapide des Données (EDA)
# 
# Le dataset UCI 697 contient 4 424 étudiants décrits par 36 caractéristiques démographiques, socio-économiques 
# et académiques. La cible (`Target`) comporte trois modalités :
# - `Dropout` (Abandon)
# - `Enrolled` (En cours)
# - `Graduate` (Diplômé)

# %%
import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib'
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    from IPython.display import display
except ImportError:
    display = print

# Configuration graphique
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.size': 11, 'figure.titlesize': 13, 'axes.labelsize': 11})

# Chargement des données via ucimlrepo ou repli local (data.csv)
try:
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=697)
    X_raw = dataset.data.features
    y_raw = dataset.data.targets
    df = pd.concat([X_raw, y_raw], axis=1)
    print("Données chargées avec succès via ucimlrepo.")
except Exception as e:
    print(f"Chargement local de secours (data.csv) : {e}")
    df = pd.read_csv('data.csv', sep=';')

# Affichage des dimensions
print(f"Dimensions du dataset : {df.shape[0]} lignes, {df.shape[1]} colonnes (36 features + 1 Target)")
display(df.head(3))

# %% [markdown]
# ### Contrôle de la qualité des données (valeurs manquantes et doublons)

# %%
# Vérification des valeurs manquantes et doublons
valeurs_manquantes = df.isnull().sum().sum()
doublons = df.duplicated().sum()

print(f"Nombre total de valeurs manquantes (NaN) : {valeurs_manquantes}")
print(f"Nombre de lignes dupliquées               : {doublons}")

# %% [markdown]
# ### Analyse de la distribution de la variable cible `Target`

# %%
# Distribution des classes
distrib = df['Target'].value_counts()
pourcentages = df['Target'].value_counts(normalize=True) * 100

df_distrib = pd.DataFrame({'Effectif': distrib, 'Pourcentage (%)': pourcentages.round(2)})
display(df_distrib)

# Visualisation simple et claire
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(distrib.index, distrib.values, color=['#2ca02c', '#d62728', '#ff7f0e'], edgecolor='black', alpha=0.85, width=0.55)

for bar in bars:
    yval = bar.get_height()
    pct = (yval / len(df)) * 100
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 40, f"{yval:,}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_title("Distribution de la Variable Cible (Target)", pad=15, fontweight='bold')
ax.set_ylabel("Nombre d'étudiants")
ax.set_ylim(0, distrib.max() * 1.15)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Section 2 : Prétraitements Justifiés & Partitionnement
# 
# 1. **Label Encoding sur `Target` :**
#    - `Dropout` $\rightarrow$ 0
#    - `Enrolled` $\rightarrow$ 1
#    - `Graduate` $\rightarrow$ 2
# 2. **Découpage Train / Test (80% / 20%) AVANT transformation :**
#    - Prévention absolue de la fuite d'information (*data leakage*).
#    - Stratification (`stratify=y`) pour conserver la proportion de la classe minoritaire `Enrolled` (18 %).
#    - Graine fixée à `random_state=8`.
# 3. **Mise à l'échelle sélective :**
#    - L'Arbre de Décision travaille sur les données brutes (insensible aux échelles).
#    - `StandardScaler` sera appliqué uniquement sur les 10 variables retenues pour la Régression Logistique, le SVM et K-Means.

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Séparation caractéristiques / cible
X = df.drop(columns=['Target'])
target_mapping = {'Dropout': 0, 'Enrolled': 1, 'Graduate': 2}
y = df['Target'].map(target_mapping)

# Split stratifié
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=8
)

print(f"Jeu d'entraînement (Train) : {X_train.shape[0]} étudiants ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"Jeu de test (Test)         : {X_test.shape[0]} étudiants ({X_test.shape[0]/len(df)*100:.1f}%)")

strat_check = pd.DataFrame({
    'Classe': ['Dropout (0)', 'Enrolled (1)', 'Graduate (2)'],
    'Train (%)': [(y_train == 0).mean() * 100, (y_train == 1).mean() * 100, (y_train == 2).mean() * 100],
    'Test (%)': [(y_test == 0).mean() * 100, (y_test == 1).mean() * 100, (y_test == 2).mean() * 100]
}).round(2)
display(strat_check)

# %% [markdown]
# ## Section 3 : Sélection des Caractéristiques via Arbre de Décision (*From Scratch*)
# 
# Implémentation **100 % en NumPy et Pandas**, sans `sklearn.tree` :
# - **Gini :** $Gini(S) = 1 - \sum_{k=0}^{2} p_k^2$
# - **Gain d'Information :** $\Delta Gini = Gini(Parent) - \left( \frac{N_L}{N} Gini(L) + \frac{N_R}{N} Gini(R) \right)$
# - **Importance de la variable :** $\sum \frac{N_{nœud}}{N_{total}} \times \Delta Gini$

# %%
def compute_gini(y_subset):
    """
    Calcule l'indice d'impureté de Gini pour un sous-ensemble d'étiquettes :
    Gini = 1 - sum(p_k^2)
    """
    n = len(y_subset)
    if n == 0:
        return 0.0
    counts = np.bincount(y_subset, minlength=3)
    proportions = counts / n
    return 1.0 - np.sum(proportions ** 2)

class CustomDecisionTree:
    """
    Arbre de décision CART multiclasse codé 100% avec NumPy & Pandas.
    Trouve les meilleurs seuils (x <= seuil) maximisant le Gain de Gini.
    """
    def __init__(self, max_depth=5, min_samples_split=20, n_thresholds=35):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_thresholds = n_thresholds
        self.feature_names = None
        self.feature_importances_ = None
        self.tree = None

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_mat = X.values
        else:
            self.feature_names = [f"feat_{i}" for i in range(X.shape[1])]
            X_mat = np.asarray(X)
            
        y_arr = np.asarray(y)
        self.n_total_samples = len(y_arr)
        self.feature_importances_raw = np.zeros(X_mat.shape[1])
        
        # Construction récursive de l'arbre
        self.tree = self._grow_tree(X_mat, y_arr, depth=0)
        
        # Normalisation des importances de variables (somme = 1.0)
        total_imp = np.sum(self.feature_importances_raw)
        if total_imp > 0:
            self.feature_importances_ = self.feature_importances_raw / total_imp
        else:
            self.feature_importances_ = self.feature_importances_raw
        return self

    def _grow_tree(self, X, y, depth):
        n_samples, n_features = X.shape
        gini_parent = compute_gini(y)
        
        # Classe majoritaire du nœud
        counts = np.bincount(y, minlength=3)
        maj_class = int(np.argmax(counts))
        
        # Conditions d'arrêt : profondeur max, effectif insuffisant, ou nœud 100% pur
        if depth >= self.max_depth or n_samples < self.min_samples_split or gini_parent == 0:
            return {'leaf': True, 'value': maj_class, 'samples': n_samples, 'gini': gini_parent}
        
        best_gain = 0.0
        best_feat = None
        best_thresh = None
        best_left_mask = None
        
        # Parcours de l'ensemble des caractéristiques
        for feat in range(n_features):
            vals = X[:, feat]
            unique_vals = np.unique(vals)
            if len(unique_vals) <= 1:
                continue
                
            # Sélection de seuils candidats (quantiles pour variables continues, midpoints sinon)
            if len(unique_vals) > self.n_thresholds:
                thresholds = np.percentile(vals, np.linspace(2, 98, self.n_thresholds))
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
                
            for thresh in thresholds:
                left_mask = vals <= thresh
                n_left = np.sum(left_mask)
                n_right = n_samples - n_left
                
                if n_left == 0 or n_right == 0:
                    continue
                    
                gini_left = compute_gini(y[left_mask])
                gini_right = compute_gini(y[~left_mask])
                
                # Gain d'information = Gini_parent - Gini_moyen_pondéré
                gain = gini_parent - ((n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
                    best_left_mask = left_mask
                    
        # Si aucun gain significatif n'est détecté, arrêt en feuille
        if best_gain <= 1e-7:
            return {'leaf': True, 'value': maj_class, 'samples': n_samples, 'gini': gini_parent}
            
        # Cumul de l'importance pondérée par le volume d'échantillons du nœud
        importance_delta = (n_samples / self.n_total_samples) * best_gain
        self.feature_importances_raw[best_feat] += importance_delta
        
        # Scission récursive gauche et droite
        left_subtree = self._grow_tree(X[best_left_mask], y[best_left_mask], depth + 1)
        right_subtree = self._grow_tree(X[~best_left_mask], y[~best_left_mask], depth + 1)
        
        return {
            'leaf': False,
            'feature': best_feat,
            'threshold': best_thresh,
            'gain': best_gain,
            'samples': n_samples,
            'gini': gini_parent,
            'left': left_subtree,
            'right': right_subtree
        }

    def _predict_row(self, node, row):
        if node['leaf']:
            return node['value']
        if row[node['feature']] <= node['threshold']:
            return self._predict_row(node['left'], row)
        else:
            return self._predict_row(node['right'], row)

    def predict(self, X):
        X_mat = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return np.array([self._predict_row(self.tree, row) for row in X_mat])

# %% [markdown]
# ### Entraînement de l'Arbre et Extraction du Top 10 des Caractéristiques

# %%
# Entraînement sur X_train brut
tree_model = CustomDecisionTree(max_depth=5, min_samples_split=20, n_thresholds=35)
tree_model.fit(X_train, y_train)

# Classement des variables par importance
importances = pd.Series(tree_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
top_10_features = list(importances.head(10).index)

print("=== TOP 10 DES CARACTÉRISTIQUES RETENUES PAR L'ARBRE ===")
df_top10 = pd.DataFrame({
    'Caractéristique': top_10_features,
    'Importance Relative (%)': (importances.head(10).values * 100).round(2)
})
display(df_top10)

# Graphique horizontal des importances
fig, ax = plt.subplots(figsize=(9, 5))
y_pos = np.arange(len(top_10_features))
ax.barh(y_pos, df_top10['Importance Relative (%)'], color='#1f77b4', edgecolor='black', alpha=0.85)
ax.set_yticks(y_pos)
ax.set_yticklabels(top_10_features)
ax.invert_yaxis()
ax.set_xlabel("Importance relative de Gini (%)")
ax.set_title("Top 10 des caractéristiques prédictives de la réussite / du décrochage", fontweight='bold', pad=12)

for i, v in enumerate(df_top10['Importance Relative (%)']):
    ax.text(v + 0.8, i, f"{v:.2f}%", va='center', fontsize=9, fontweight='bold')

ax.set_xlim(0, df_top10['Importance Relative (%)'].max() * 1.15)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Filtrage des jeux Train et Test sur le Top 10

# %%
X_train_top = X_train[top_10_features].copy()
X_test_top = X_test[top_10_features].copy()

print(f"Dimensions réduites de X_train : {X_train_top.shape}")
print(f"Dimensions réduites de X_test  : {X_test_top.shape}")

# %% [markdown]
# ## Section 4 : Classification Supervisée — Régression Logistique vs SVM
# 
# 1. Standardisation via `StandardScaler` (fit sur Train, transform sur Test).
# 2. Utilisation de `class_weight='balanced'` pour compenser le déficit de la classe `Enrolled`.
# 3. Réglage fin des hyperparamètres via `GridSearchCV` (3 ou 5-fold CV).

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, f1_score, confusion_matrix, roc_curve, auc

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_top)
X_test_scaled = scaler.transform(X_test_top)

target_names = ['Dropout (0)', 'Enrolled (1)', 'Graduate (2)']

# %% [markdown]
# ### 1. Régression Logistique : Baseline vs Version Optimisée

# %%
# Modèle standard (Baseline par défaut)
lr_base = LogisticRegression(max_iter=1000, random_state=8)
lr_base.fit(X_train_scaled, y_train)
y_pred_lr_base = lr_base.predict(X_test_scaled)
f1_macro_lr_base = f1_score(y_test, y_pred_lr_base, average='macro')

# Modèle optimisé avec class_weight='balanced' et réglage de C
param_grid_lr = {'C': [0.01, 0.1, 1.0, 10.0]}
grid_lr = GridSearchCV(
    LogisticRegression(class_weight='balanced', max_iter=1000, random_state=8),
    param_grid=param_grid_lr,
    cv=5,
    scoring='f1_macro'
)
grid_lr.fit(X_train_scaled, y_train)
best_lr = grid_lr.best_estimator_
y_pred_lr = best_lr.predict(X_test_scaled)
f1_macro_lr_opt = f1_score(y_test, y_pred_lr, average='macro')

print(f"Régression Logistique Standard (Défaut) - Macro F1 : {f1_macro_lr_base:.4f}")
print(f"Meilleurs hyperparamètres Régression Logistique     : {grid_lr.best_params_}")
print(f"Régression Logistique Optimisée         - Macro F1 : {f1_macro_lr_opt:.4f}")
print(f"Gain obtenu grâce à class_weight='balanced'         : +{(f1_macro_lr_opt - f1_macro_lr_base)*100:.2f} points de F1 macro")

# %% [markdown]
# ### 2. Support Vector Machine (SVM) Optimisé

# %%
param_grid_svm = {
    'C': [0.5, 1.0, 5.0],
    'kernel': ['linear', 'rbf']
}
grid_svm = GridSearchCV(
    SVC(probability=True, class_weight='balanced', random_state=8),
    param_grid=param_grid_svm,
    cv=3,
    scoring='f1_macro'
)
grid_svm.fit(X_train_scaled, y_train)
best_svm = grid_svm.best_estimator_
y_pred_svm = best_svm.predict(X_test_scaled)

print(f"Meilleurs hyperparamètres SVM : {grid_svm.best_params_}")
print(f"SVM Optimisé - Macro F1       : {f1_score(y_test, y_pred_svm, average='macro'):.4f}")

# %% [markdown]
# ### 3. Évaluation comparative : F1-Scores & Rapports par classe

# %%
f1_comparatif = pd.DataFrame({
    'Modèle': ['Régression Logistique (Optimisée)', 'SVM (Optimisé)'],
    'F1 Macro': [
        f1_score(y_test, y_pred_lr, average='macro'),
        f1_score(y_test, y_pred_svm, average='macro')
    ],
    'F1 Weighted': [
        f1_score(y_test, y_pred_lr, average='weighted'),
        f1_score(y_test, y_pred_svm, average='weighted')
    ]
}).round(4)

print("=== COMPARAISON SYNTHÉTIQUE DES F1-SCORES ===")
display(f1_comparatif)

print("\n--- RAPPORT DE CLASSIFICATION : RÉGRESSION LOGISTIQUE ---")
print(classification_report(y_test, y_pred_lr, target_names=target_names, digits=4))

print("--- RAPPORT DE CLASSIFICATION : SUPPORT VECTOR MACHINE (SVM) ---")
print(classification_report(y_test, y_pred_svm, target_names=target_names, digits=4))

# %% [markdown]
# ### 4. Matrices de Confusion (Côte à Côte)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0],
            xticklabels=['Dropout', 'Enrolled', 'Graduate'],
            yticklabels=['Dropout', 'Enrolled', 'Graduate'])
axes[0].set_title("Matrice de Confusion : Régression Logistique", fontweight='bold', pad=10)
axes[0].set_xlabel("Classe Prédite")
axes[0].set_ylabel("Classe Réelle")

cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', cbar=False, ax=axes[1],
            xticklabels=['Dropout', 'Enrolled', 'Graduate'],
            yticklabels=['Dropout', 'Enrolled', 'Graduate'])
axes[1].set_title(f"Matrice de Confusion : SVM ({best_svm.kernel.capitalize()}, C={best_svm.C})", fontweight='bold', pad=10)
axes[1].set_xlabel("Classe Prédite")
axes[1].set_ylabel("Classe Réelle")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 5. Courbes ROC Multiclasses (One-vs-Rest) & Calcul des AUC

# %%
lr_probs = best_lr.predict_proba(X_test_scaled)
svm_probs = best_svm.predict_proba(X_test_scaled)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
classes_info = [
    (0, 'Dropout', '#d62728'),
    (1, 'Enrolled', '#ff7f0e'),
    (2, 'Graduate', '#2ca02c')
]

# ROC - Régression Logistique
for c, label, color in classes_info:
    fpr, tpr, _ = roc_curve((y_test == c).astype(int), lr_probs[:, c])
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
axes[0].plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.7)
axes[0].set_title("Courbes ROC : Régression Logistique (OvR)", fontweight='bold', pad=10)
axes[0].set_xlabel("Taux de Faux Positifs (FPR)")
axes[0].set_ylabel("Taux de Vrais Positifs (TPR)")
axes[0].legend(loc="lower right")

# ROC - SVM
for c, label, color in classes_info:
    fpr, tpr, _ = roc_curve((y_test == c).astype(int), svm_probs[:, c])
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
axes[1].plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.7)
axes[1].set_title("Courbes ROC : SVM (OvR)", fontweight='bold', pad=10)
axes[1].set_xlabel("Taux de Faux Positifs (FPR)")
axes[1].set_ylabel("Taux de Vrais Positifs (TPR)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Section 5 : Clustering Non Supervisé — Profilage des Étudiants via K-Means
# 
# 1. Recherche du nombre de clusters $K \in [2, 8]$ via le **Silhouette Score**.
# 2. Entraînement de K-Means ($K^*=3$) avec `init='k-means++'` et `n_init=10`.
# 3. Interprétation des centroïdes dé-standardisés (`scaler.inverse_transform`).
# 4. Tableau croisé (`pd.crosstab`) normalisé en % pour évaluer la corrélation naturelle avec les statuts réels.

# %%
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

k_values = range(2, 9)
silhouette_scores = []

for k in k_values:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=8)
    cluster_labels = km.fit_predict(X_train_scaled)
    score = silhouette_score(X_train_scaled, cluster_labels)
    silhouette_scores.append(score)

# Tracé du score de silhouette
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(k_values, silhouette_scores, marker='o', linewidth=2.2, color='#1f77b4', markersize=7)
ax.set_title("Évolution du Silhouette Score selon le nombre de clusters K", fontweight='bold', pad=12)
ax.set_xlabel("Nombre de clusters (K)")
ax.set_ylabel("Score de Silhouette Moyen")
ax.set_xticks(list(k_values))
ax.axvline(x=3, color='#d62728', linestyle='--', alpha=0.8, label="Choix K*=3 (Cohérence métier 3 statuts)")
ax.legend()
plt.tight_layout()
plt.show()

best_math_k = k_values[np.argmax(silhouette_scores)]
print(f"Maximum mathématique du score de silhouette : K = {best_math_k} ({max(silhouette_scores):.4f})")
print(f"Choix retenu pour l'interprétation métier : K* = 3 (Silhouette = {silhouette_scores[1]:.4f})")

# %% [markdown]
# ### Entraînement de K-Means ($K^*=3$) et Interprétation des Centroïdes dé-standardisés

# %%
kmeans_model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=8)
train_clusters = kmeans_model.fit_predict(X_train_scaled)

# Reconversion des centroïdes dans les échelles d'origine
centroids_original = scaler.inverse_transform(kmeans_model.cluster_centers_)
df_centroids = pd.DataFrame(centroids_original, columns=top_10_features)
df_centroids.index = [f"Cluster {i}" for i in range(3)]

print("=== VALEURS MOYENNES DES CENTROÏDES DANS L'ÉCHELLE D'ORIGINE ===")
display(df_centroids.round(2).T)

# %% [markdown]
# ### Confrontation des Clusters avec les Étiquettes Réelles (`pd.crosstab`)

# %%
y_train_named = y_train.map({0: 'Dropout', 1: 'Enrolled', 2: 'Graduate'})
crosstab_pct = pd.crosstab(
    train_clusters, y_train_named, 
    normalize='index'
) * 100
crosstab_pct.index = [f"Cluster {i}" for i in range(3)]

crosstab_counts = pd.crosstab(train_clusters, y_train_named)
crosstab_counts.index = [f"Cluster {i}" for i in range(3)]
crosstab_counts['Total Étudiants'] = crosstab_counts.sum(axis=1)

print("=== TABLEAU CROISÉ : EFFECTIFS RÉELS PAR CLUSTER ===")
display(crosstab_counts)

print("\n=== TABLEAU CROISÉ : PROPORTIONS NORMALISÉES PAR CLUSTER (%) ===")
display(crosstab_pct.round(2))

# Graphique à barres empilées
fig, ax = plt.subplots(figsize=(8, 4.5))
crosstab_pct[['Dropout', 'Enrolled', 'Graduate']].plot(
    kind='bar', stacked=True, ax=ax,
    color=['#d62728', '#ff7f0e', '#2ca02c'], edgecolor='black', alpha=0.85
)
ax.set_title("Composition réelle de chaque Cluster non supervisé (K=3)", fontweight='bold', pad=12)
ax.set_xlabel("Cluster K-Means")
ax.set_ylabel("Pourcentage au sein du cluster (%)")
ax.legend(title="Statut Réel", bbox_to_anchor=(1.02, 1), loc='upper left')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Section 6 : Synthèse des Résultats Clés pour le Rapport Universitaire
# 
# ### 1. Facteurs Déterminants du Décrochage (Arbre from scratch)
# - **Performance académique immédiate :** `Curricular units 2nd sem (approved)` concentre plus de 72 % du pouvoir prédictif. Un étudiant qui ne valide pas ses modules de 2e semestre décroche quasi-systématiquement.
# - **Solvabilité financière :** `Tuition fees up to date` arrive en 2e position (~9 % d'importance). L'irrégularité de paiement des droits d'inscription est le principal signal précurseur d'abandon extra-académique.
# - **Âge et engagement initial :** L'âge élevé à l'inscription et le nombre d'unités inscrites sans validation au 1er semestre augmentent significativement le risque.
# 
# ### 2. Classification Supervisée (Régression Logistique vs SVM)
# - **Régulation du déséquilibre :** L'activation de `class_weight='balanced'` apporte un gain de +3,07 points de F1 macro en évitant d'ignorer la classe minoritaire `Enrolled`.
# - **Comparatif des modèles :**
#   - Le **SVM** (noyau linéaire, $C=1.0$) et la **Régression Logistique** ($C=1.0$) obtiennent des performances équivalentes avec un léger avantage pour le SVM (F1 macro = 0.6604 vs 0.6554, F1 weighted = 0.7147 vs 0.7135).
#   - Les courbes ROC confirment une discrimination quasi-parfaite sur les extrêmes : **AUC $\approx$ 0.88** pour `Dropout` et **AUC $\approx$ 0.89** pour `Graduate`.
#   - La classe `Enrolled` est la plus instable (AUC $\approx$ 0.77), constituant une zone de transition entre succès et échec.
# 
# ### 3. Typologie des Étudiants par Clustering ($K^*=3$)
# - **Cluster 0 (Haute Réussite / Diplômés) :** ~5,5 modules validés par semestre, 100% à jour de cotisations, admission élevée $\rightarrow$ Plus de 80% de `Graduate`.
# - **Cluster 1 (Décrochage / Risque Critique) :** Moins de 0,5 module validé, taux d'impayés important, étudiants plus âgés $\rightarrow$ Plus de 75% de `Dropout`.
# - **Cluster 2 (Parcours Hybride / Fragilité modérée) :** 2 à 4 modules validés, fort volume d'évaluations $\rightarrow$ Forte concentration d'étudiants `Enrolled`.
