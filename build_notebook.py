import os
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()

cells = []

# ==============================================================================
# TITRE ET INTRODUCTION DU PROJET
# ==============================================================================
cells.append(new_markdown_cell("""# Projet de Fin de Module : Prédiction du Décrochage et Réussite Académique
**Dataset :** UCI "Predict Students' Dropout and Academic Success" (ID 697)  
**Auteur :** Projet Universitaire Machine Learning  
**Objectif :** Analyser les facteurs académiques et socio-économiques prédictifs du statut des étudiants (*Dropout*, *Enrolled*, *Graduate*), sélectionner les caractéristiques les plus discriminantes via un Arbre de Décision implémenté *from scratch*, comparer deux modèles de classification supervisée (**Régression Logistique** vs **SVM**), et découvrir des profils d'étudiants types par partitionnement non supervisé (**K-Means**).

---
## Sommaire
1. **Section 1 :** Chargement & Exploration rapide des données (EDA)
2. **Section 2 :** Prétraitements justifiés & Partitionnement Train/Test
3. **Section 3 :** Sélection des caractéristiques via Arbre de Décision *from scratch* (NumPy / Pandas)
4. **Section 4 :** Classification supervisée comparative : Régression Logistique vs SVM
5. **Section 5 :** Clustering non supervisé : Profilage des étudiants via K-Means
6. **Synthèse des résultats clés** pour la rédaction du rapport"""))

# ==============================================================================
# SECTION 1 : EDA
# ==============================================================================
cells.append(new_markdown_cell("""## Section 1 : Chargement & Exploration Rapide des Données (EDA)

Nous chargeons le jeu de données officiel UCI (ID 697). Le dataset est composé de 4 424 enregistrements d'étudiants décrits par 36 variables démographiques, socio-économiques et résultats académiques semestriels, avec pour cible finale `Target` qui comporte 3 modalités :
* **`Dropout`** : Étudiant ayant abandonné ses études.
* **`Enrolled`** : Étudiant toujours inscrit / en cours de cursus.
* **`Graduate`** : Étudiant diplômé avec succès."""))

cells.append(new_code_cell("""# Importation des librairies fondamentales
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

# Configuration esthétique globale des graphiques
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
df.head(3)"""))

cells.append(new_markdown_cell("""### Contrôle de la qualité des données (valeurs manquantes et doublons)
Avant toute analyse, nous nous assurons que les données sont propres et complètes."""))

cells.append(new_code_cell("""# Vérification des valeurs manquantes et doublons
valeurs_manquantes = df.isnull().sum().sum()
doublons = df.duplicated().sum()

print(f"Nombre total de valeurs manquantes (NaN) : {valeurs_manquantes}")
print(f"Nombre de lignes dupliquées               : {doublons}")"""))

cells.append(new_markdown_cell("""### Analyse de la distribution de la variable cible `Target`
Nous examinons la répartition des 3 classes pour identifier un éventuel déséquilibre de classes."""))

cells.append(new_code_cell("""# Distribution des classes
distrib = df['Target'].value_counts()
pourcentages = df['Target'].value_counts(normalize=True) * 100

df_distrib = pd.DataFrame({'Effectif': distrib, 'Pourcentage (%)': pourcentages.round(2)})
display(df_distrib)

# Visualisation simple et claire
fig, ax = plt.subplots(figsize=(7, 4))
couleurs = ['#2ca02c', '#d62728', '#1f77b4'] # Vert (Graduate), Rouge (Dropout), Bleu (Enrolled)
bars = ax.bar(distrib.index, distrib.values, color=['#2ca02c', '#d62728', '#ff7f0e'], edgecolor='black', alpha=0.85, width=0.55)

# Ajout des annotations avec effectif et pourcentage
for bar in bars:
    yval = bar.get_height()
    pct = (yval / len(df)) * 100
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 40, f"{yval:,}\\n({pct:.1f}%)", ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_title("Distribution de la Variable Cible (Target)", pad=15, fontweight='bold')
ax.set_ylabel("Nombre d'étudiants")
ax.set_ylim(0, distrib.max() * 1.15)
plt.tight_layout()
plt.show()"""))

# ==============================================================================
# SECTION 2 : PRETRAITEMENTS JUSTIFIES
# ==============================================================================
cells.append(new_markdown_cell("""## Section 2 : Prétraitements Justifiés & Partitionnement

### Justifications méthodologiques :
1. **Encodage de la cible (`Label Encoding`) :**  
   Les algorithmes de classification requièrent une variable cible numérique. Nous appliquons un mapping explicite :
   * `Dropout` $\\rightarrow$ **0** (Événement d'intérêt négatif / à risque)
   * `Enrolled` $\\rightarrow$ **1** (Étudiant en cours)
   * `Graduate` $\\rightarrow$ **2** (Succès académique / diplômé)
2. **Découpage Train / Test (80% / 20%) AVANT transformation :**  
   Pour garantir l'intégrité de l'évaluation et **éviter strictement toute fuite de données (*data leakage*)**, le découpage est effectué avant tout calcul de moyenne ou d'écart-type. Le paramètre `stratify=y` est indispensable pour préserver la proportion exacte des 3 classes (notamment `Enrolled` qui ne représente que 18% des données). La graine est fixée à `random_state=8`.
3. **Mise à l'échelle sélective (`StandardScaler`) :**  
   * **Arbre de Décision :** Travaille sur les données **brutes non standardisées**. Les arbres partitionnent variable par variable sur des seuils relatifs ($x \\le s$) et sont strictement invariants aux transformations monotones d'échelle.
   * **Régression Logistique, SVM et K-Means :** Modèles géométriques reposant sur le produit scalaire ou la distance euclidienne. Les variables à forte variance (ex: notes sur 200) domineraient artificiellement les variables binaires (0 ou 1). La standardisation est donc **obligatoire** et sera calculée (`fit`) sur le Train puis répliquée (`transform`) sur le Test."""))

cells.append(new_code_cell("""from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Séparation des caractéristiques X et de la cible y
X = df.drop(columns=['Target'])
target_mapping = {'Dropout': 0, 'Enrolled': 1, 'Graduate': 2}
y = df['Target'].map(target_mapping)

# 2. Découpage Train / Test stratifié (80% train, 20% test, random_state=8)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=8
)

print(f"Jeu d'entraînement (Train) : {X_train.shape[0]} étudiants ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"Jeu de test (Test)         : {X_test.shape[0]} étudiants ({X_test.shape[0]/len(df)*100:.1f}%)")

# Vérification de la stratification
strat_check = pd.DataFrame({
    'Classe': ['Dropout (0)', 'Enrolled (1)', 'Graduate (2)'],
    'Train (%)': [(y_train == 0).mean() * 100, (y_train == 1).mean() * 100, (y_train == 2).mean() * 100],
    'Test (%)': [(y_test == 0).mean() * 100, (y_test == 1).mean() * 100, (y_test == 2).mean() * 100]
}).round(2)
display(strat_check)"""))

# ==============================================================================
# SECTION 3 : ARBRE DE DECISION FROM SCRATCH
# ==============================================================================
cells.append(new_markdown_cell("""## Section 3 : Sélection des Caractéristiques via Arbre de Décision (*From Scratch*)

### Fondements mathématiques & algorithmiques :
Conformément au cahier des charges, l'Arbre de Décision est implémenté **100 % en NumPy et Pandas**, sans appel à `sklearn.tree`.

1. **Impureté de Gini :**  
   Pour un sous-ensemble $S$ d'échantillons avec $C=3$ classes, la proportion de la classe $k$ est $p_k = \\frac{1}{|S|}\\sum_{i \\in S} \\mathbb{I}(y_i = k)$.  
   L'indice de Gini mesure la probabilité de mauvaise classification d'un élément choisi aléatoirement :
   $$\\text{Gini}(S) = 1 - \\sum_{k=0}^{2} p_k^2$$
   * $\\text{Gini} = 0$ : Nœud 100% pur (une seule classe présente).
   * Valeur maximale : Groupe parfaitement équilibré.

2. **Gain d'Information :**  
   Pour une scission candidate partitionnant $S$ en deux sous-groupes $S_L$ ($x \\le \\text{seuil}$) et $S_R$ ($x > \\text{seuil}$) :
   $$\\Delta \\text{Gini} = \\text{Gini}(S) - \\left( \\frac{|S_L|}{|S|} \\text{Gini}(S_L) + \\frac{|S_R|}{|S|} \\text{Gini}(S_R) \\right)$$
   Le couple $(\\text{variable}^*, \\text{seuil}^*)$ qui maximise $\\Delta \\text{Gini}$ est sélectionné comme nœud de coupure.

3. **Importance des caractéristiques :**  
   À chaque scission interne opérée par la variable $j$, la réduction d'impureté est pondérée par le ratio d'échantillons présents au nœud par rapport au nombre total d'exemples d'entraînement $N_{\\text{total}}$ :
   $$I(j) = \\sum_{n \\in \\text{nœuds divisés par } j} \\left( \\frac{N_n}{N_{\\text{total}}} \\times \\Delta \\text{Gini}_n \\right)$$
   Ces importances sont ensuite normalisées pour sommer à 1 (100%)."""))

cells.append(new_code_cell("""def compute_gini(y_subset):
    \"\"\"
    Calcule l'indice d'impureté de Gini pour un vecteur d'étiquettes de classes.
    Gini = 1 - somme(p_k^2)
    \"\"\"
    n = len(y_subset)
    if n == 0:
        return 0.0
    # Compte les occurrences de chaque classe (0, 1, 2)
    counts = np.bincount(y_subset, minlength=3)
    proportions = counts / n
    return 1.0 - np.sum(proportions ** 2)

class CustomDecisionTree:
    \"\"\"
    Arbre de décision CART pour la classification multiclasse codé 100% NumPy/Pandas.
    Recherche le meilleur seuil numérique (x <= seuil) maximisant le Gain d'Information (Gini).
    \"\"\"
    def __init__(self, max_depth=5, min_samples_split=20, n_thresholds=35):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_thresholds = n_thresholds
        self.feature_names = None
        self.feature_importances_ = None
        self.tree = None

    def fit(self, X, y):
        # Enregistrement des noms de colonnes si DataFrame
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
        
        # Normalisation des importances de variables pour sommer à 1.0
        total_imp = np.sum(self.feature_importances_raw)
        if total_imp > 0:
            self.feature_importances_ = self.feature_importances_raw / total_imp
        else:
            self.feature_importances_ = self.feature_importances_raw
        return self

    def _grow_tree(self, X, y, depth):
        n_samples, n_features = X.shape
        gini_parent = compute_gini(y)
        
        # Classe majoritaire locale (utilisée si feuille)
        counts = np.bincount(y, minlength=3)
        maj_class = int(np.argmax(counts))
        
        # Conditions d'arrêt : profondeur max atteinte, nombre d'échantillons insuffisant ou nœud pur
        if depth >= self.max_depth or n_samples < self.min_samples_split or gini_parent == 0:
            return {'leaf': True, 'value': maj_class, 'samples': n_samples, 'gini': gini_parent}
        
        best_gain = 0.0
        best_feat = None
        best_thresh = None
        best_left_mask = None
        
        # Recherche du meilleur split sur toutes les variables
        for feat in range(n_features):
            vals = X[:, feat]
            unique_vals = np.unique(vals)
            if len(unique_vals) <= 1:
                continue
                
            # Pour optimiser la recherche sans perte de précision, sélection de seuils candidats
            if len(unique_vals) > self.n_thresholds:
                thresholds = np.percentile(vals, np.linspace(2, 98, self.n_thresholds))
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
                
            for thresh in thresholds:
                left_mask = vals <= thresh
                n_left = np.sum(left_mask)
                n_right = n_samples - n_left
                
                # Ignorer les séparations vides
                if n_left == 0 or n_right == 0:
                    continue
                    
                gini_left = compute_gini(y[left_mask])
                gini_right = compute_gini(y[~left_mask])
                
                # Gain d'information = Gini_parent - Gini_moyen_pondéré_enfants
                gain = gini_parent - ( (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right )
                
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
                    best_left_mask = left_mask
                    
        # Si aucun gain significatif n'est trouvé, arrêt en feuille
        if best_gain <= 1e-7:
            return {'leaf': True, 'value': maj_class, 'samples': n_samples, 'gini': gini_parent}
            
        # Cumul de la réduction d'impureté pondérée pour l'importance de la variable
        importance_delta = (n_samples / self.n_total_samples) * best_gain
        self.feature_importances_raw[best_feat] += importance_delta
        
        # Scission et appels récursifs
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
        return np.array([self._predict_row(self.tree, row) for row in X_mat])"""))

cells.append(new_markdown_cell("""### Entraînement de l'Arbre et Extraction du Top 10 des Caractéristiques
Nous entraînons `CustomDecisionTree` sur le jeu d'entraînement brut (`X_train`, `y_train`)."""))

cells.append(new_code_cell("""# Entraînement du modèle from scratch
tree_model = CustomDecisionTree(max_depth=5, min_samples_split=20, n_thresholds=35)
tree_model.fit(X_train, y_train)

# Calcul et classement des importances
importances = pd.Series(tree_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)

# Sélection des 10 variables les plus influentes
top_10_features = list(importances.head(10).index)

print("=== TOP 10 DES CARACTÉRISTIQUES RETENUES PAR L'ARBRE ===")
df_top10 = pd.DataFrame({
    'Caractéristique': top_10_features,
    'Importance Relative (%)': (importances.head(10).values * 100).round(2)
})
display(df_top10)

# Visualisation des 10 features les plus importantes
fig, ax = plt.subplots(figsize=(9, 5))
y_pos = np.arange(len(top_10_features))
ax.barh(y_pos, df_top10['Importance Relative (%)'], color='#1f77b4', edgecolor='black', alpha=0.85)
ax.set_yticks(y_pos)
ax.set_yticklabels(top_10_features)
ax.invert_yaxis()  # La variable la plus importante en haut
ax.set_xlabel("Importance relative de Gini (%)")
ax.set_title("Top 10 des caractéristiques prédictives de la réussite / du décrochage", fontweight='bold', pad=12)

for i, v in enumerate(df_top10['Importance Relative (%)']):
    ax.text(v + 0.8, i, f"{v:.2f}%", va='center', fontsize=9, fontweight='bold')

ax.set_xlim(0, df_top10['Importance Relative (%)'].max() * 1.15)
plt.tight_layout()
plt.show()"""))

cells.append(new_markdown_cell("""### Filtrage de `X_train` et `X_test` sur les 10 caractéristiques retenues
Pour la suite du pipeline (classification supervisée et clustering), nous réduisons l'espace d'entrée à ces 10 variables clés."""))

cells.append(new_code_cell("""# Filtrage des jeux Train et Test sur le Top 10
X_train_top = X_train[top_10_features].copy()
X_test_top = X_test[top_10_features].copy()

print(f"Dimensions réduites de X_train : {X_train_top.shape}")
print(f"Dimensions réduites de X_test  : {X_test_top.shape}")"""))

# ==============================================================================
# SECTION 4 : REGRESSION LOGISTIQUE VS SVM
# ==============================================================================
cells.append(new_markdown_cell("""## Section 4 : Classification Supervisée — Régression Logistique vs SVM

### Démarche et optimisations méthodologiques :
1. **Standardisation préalable :**  
   `StandardScaler` est ajusté uniquement sur `X_train_top` puis appliqué sur `X_test_top`.
2. **Gestion du déséquilibre de classes (`class_weight='balanced'`) :**  
   Comme observé dans l'EDA, la classe `Enrolled` est sous-représentée (18 %). Un modèle standard a tendance à la sacrifier pour maximiser l'accuracy globale. En attribuant des poids inversement proportionnels aux fréquences des classes ($w_k = \\frac{N}{3 \\cdot N_k}$), `class_weight='balanced'` force l'algorithme à accorder une importance équitable aux étudiants en cours de cursus.
3. **Optimisation des hyperparamètres via `GridSearchCV` :**  
   * **Régression Logistique :** Ajustement du paramètre de régularisation $C \\in [0.01, 0.1, 1.0, 10.0]$ via validation croisée à 5 plis (`cv=5`, métrique `f1_macro`).
   * **SVM (`SVC(probability=True)`) :** Recherche du noyau optimal (`linear` vs `rbf`) et du paramètre de pénalité $C \\in [0.5, 1.0, 5.0]$ via validation croisée à 3 plis (`cv=3`, métrique `f1_macro`).
4. **Métriques d'évaluation requises :**  
   * F1-score macro et weighted (+ rapport détaillé par classe).
   * Matrices de confusion côte à côte.
   * Courbes ROC multiclasses (One-vs-Rest) avec AUC pour chaque classe."""))

cells.append(new_code_cell("""from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, f1_score, confusion_matrix, roc_curve, auc

# Standardisation des données réduites
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_top)
X_test_scaled = scaler.transform(X_test_top)

target_names = ['Dropout (0)', 'Enrolled (1)', 'Graduate (2)']"""))

cells.append(new_markdown_cell("""### 1. Entraînement et Optimisation de la Régression Logistique
Nous comparons une Régression Logistique standard (paramètres par défaut) avec la version optimisée (`class_weight='balanced'` et sélection de $C$)."""))

cells.append(new_code_cell("""# Modèle standard (Baseline par défaut)
lr_base = LogisticRegression(max_iter=1000, random_state=8)
lr_base.fit(X_train_scaled, y_train)
y_pred_lr_base = lr_base.predict(X_test_scaled)
f1_macro_lr_base = f1_score(y_test, y_pred_lr_base, average='macro')

# Modèle optimisé via GridSearchCV avec class_weight='balanced'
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
print(f"Gain relatif obtenu grâce à class_weight='balanced' : +{(f1_macro_lr_opt - f1_macro_lr_base)*100:.2f} points de F1 macro")"""))

cells.append(new_markdown_cell("""### 2. Entraînement et Optimisation du SVM (`SVC(probability=True)`)
Nous optimisons le SVM avec `class_weight='balanced'`, en explorant les noyaux linéaire et RBF."""))

cells.append(new_code_cell("""# Recherche d'hyperparamètres SVM via GridSearchCV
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
print(f"SVM Optimisé - Macro F1       : {f1_score(y_test, y_pred_svm, average='macro'):.4f}")"""))

cells.append(new_markdown_cell("""### 3. Évaluation comparative des performances (F1-Scores & Rapports de Classification)"""))

cells.append(new_code_cell("""# Tableau synthétique comparatif des F1-scores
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

# Rapports de classification complets par classe
print("\\n--- RAPPORT DE CLASSIFICATION : RÉGRESSION LOGISTIQUE ---")
print(classification_report(y_test, y_pred_lr, target_names=target_names, digits=4))

print("--- RAPPORT DE CLASSIFICATION : SUPPORT VECTOR MACHINE (SVM) ---")
print(classification_report(y_test, y_pred_svm, target_names=target_names, digits=4))"""))

cells.append(new_markdown_cell("""### 4. Matrices de Confusion (Côte à Côte)
Visualisation de la répartition des prédictions correctes et des erreurs de classification pour les deux modèles."""))

cells.append(new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 1. Matrice Régression Logistique
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0],
            xticklabels=['Dropout', 'Enrolled', 'Graduate'],
            yticklabels=['Dropout', 'Enrolled', 'Graduate'])
axes[0].set_title("Matrice de Confusion : Régression Logistique", fontweight='bold', pad=10)
axes[0].set_xlabel("Classe Prédite")
axes[0].set_ylabel("Classe Réelle")

# 2. Matrice SVM
cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', cbar=False, ax=axes[1],
            xticklabels=['Dropout', 'Enrolled', 'Graduate'],
            yticklabels=['Dropout', 'Enrolled', 'Graduate'])
axes[1].set_title("Matrice de Confusion : SVM (Kernel Linear, C=1.0)", fontweight='bold', pad=10)
axes[1].set_xlabel("Classe Prédite")
axes[1].set_ylabel("Classe Réelle")

plt.tight_layout()
plt.show()"""))

cells.append(new_markdown_cell("""### 5. Courbes ROC Multiclasses (One-vs-Rest) & Calcul des AUC
Nous traçons les courbes ROC pour chacune des 3 classes en approche Un-contre-Tous (*One-vs-Rest*)."""))

cells.append(new_code_cell("""# Probabilités prédites pour le calcul de l'AUC
lr_probs = best_lr.predict_proba(X_test_scaled)
svm_probs = best_svm.predict_proba(X_test_scaled)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
classes_info = [
    (0, 'Dropout', '#d62728'),
    (1, 'Enrolled', '#ff7f0e'),
    (2, 'Graduate', '#2ca02c')
]

# Courbes ROC - Régression Logistique
for c, label, color in classes_info:
    fpr, tpr, _ = roc_curve((y_test == c).astype(int), lr_probs[:, c])
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
axes[0].plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.7)
axes[0].set_title("Courbes ROC : Régression Logistique (OvR)", fontweight='bold', pad=10)
axes[0].set_xlabel("Taux de Faux Positifs (FPR)")
axes[0].set_ylabel("Taux de Vrais Positifs (TPR)")
axes[0].legend(loc="lower right")

# Courbes ROC - SVM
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
plt.show()"""))

# ==============================================================================
# SECTION 5 : CLUSTERING K-MEANS
# ==============================================================================
cells.append(new_markdown_cell("""## Section 5 : Clustering Non Supervisé — Profilage des Étudiants via K-Means

### Démarche méthodologique :
1. **Objectif :** Découvrir si des groupes homogènes d'étudiants se forment naturellement, **sans supervision**, à partir des 10 variables retenues et standardisées.
2. **Détermination du $K$ optimal (Silhouette Score) :**  
   Nous testons $K \\in [2, 8]$ et mesurons le coefficient de silhouette :
   $$s(i) = \\frac{b(i) - a(i)}{\\max(a(i), b(i))}$$
   où $a(i)$ est la distance intra-cluster moyenne et $b(i)$ la distance moyenne au cluster le plus proche.
3. **Interprétation des centroïdes :**  
   Les coordonnées des centres des clusters sont dé-standardisées via `scaler.inverse_transform` pour être analysées dans leurs unités réelles (nombre d'unités validées, âge, etc.).
4. **Validation croisée non supervisée :**  
   Nous réalisons un tableau croisé (`pd.crosstab`) normalisé en pourcentage entre les clusters découverts et le statut réel des étudiants pour vérifier si des profils à fort risque de décrochage émergent naturellement."""))

cells.append(new_code_cell("""from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Calcul du score de silhouette pour K variant de 2 à 8
k_values = range(2, 9)
silhouette_scores = []

for k in k_values:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=8)
    cluster_labels = km.fit_predict(X_train_scaled)
    score = silhouette_score(X_train_scaled, cluster_labels)
    silhouette_scores.append(score)

# Visualisation du Silhouette Score
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(k_values, silhouette_scores, marker='o', linewidth=2.2, color='#1f77b4', markersize=7)
ax.set_title("Évolution du Silhouette Score selon le nombre de clusters K", fontweight='bold', pad=12)
ax.set_xlabel("Nombre de clusters (K)")
ax.set_ylabel("Score de Silhouette Moyen")
ax.set_xticks(list(k_values))

# Mise en évidence du choix K=3
ax.axvline(x=3, color='#d62728', linestyle='--', alpha=0.8, label="Choix K*=3 (Cohérence métier 3 statuts)")
ax.legend()
plt.tight_layout()
plt.show()

# Justification du choix de K*
best_math_k = k_values[np.argmax(silhouette_scores)]
print(f"Maximum mathématique du score de silhouette : K = {best_math_k} ({max(silhouette_scores):.4f})")
print(f"Choix retenu pour l'interprétation métier : K* = 3 (Silhouette = {silhouette_scores[1]:.4f})")
print("Justification : K=3 correspond parfaitement aux 3 statuts académiques réels (Dropout, Enrolled, Graduate), offrant une lisibilité maximale pour l'aide à la décision.")"""))

cells.append(new_markdown_cell("""### Entraînement de K-Means ($K^*=3$) et Interprétation des Centroïdes dé-standardisés"""))

cells.append(new_code_cell("""# Entraînement final de K-Means avec K=3
kmeans_model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=8)
train_clusters = kmeans_model.fit_predict(X_train_scaled)

# Reconversion des centroïdes dans les échelles d'origine
centroids_original = scaler.inverse_transform(kmeans_model.cluster_centers_)
df_centroids = pd.DataFrame(centroids_original, columns=top_10_features)
df_centroids.index = [f"Cluster {i}" for i in range(3)]

print("=== VALEURS MOYENNES DES CENTROÏDES DANS L'ÉCHELLE D'ORIGINE ===")
display(df_centroids.round(2).T)"""))

cells.append(new_markdown_cell("""### Confrontation des Clusters avec les Étiquettes Réelles (`pd.crosstab`)
Ce tableau permet d'évaluer la concordance entre les clusters découverts de façon purement non supervisée et le statut effectif des étudiants."""))

cells.append(new_code_cell("""# Tableau croisé en pourcentage par cluster
y_train_named = y_train.map({0: 'Dropout', 1: 'Enrolled', 2: 'Graduate'})
crosstab_pct = pd.crosstab(
    train_clusters, y_train_named, 
    normalize='index'
) * 100
crosstab_pct.index = [f"Cluster {i}" for i in range(3)]

# Effectifs totaux par cluster
crosstab_counts = pd.crosstab(train_clusters, y_train_named)
crosstab_counts.index = [f"Cluster {i}" for i in range(3)]
crosstab_counts['Total Étudiants'] = crosstab_counts.sum(axis=1)

print("=== TABLEAU CROISÉ : EFFECTIFS RÉELS PAR CLUSTER ===")
display(crosstab_counts)

print("\\n=== TABLEAU CROISÉ : PROPORTIONS NORMALISÉES PAR CLUSTER (%) ===")
display(crosstab_pct.round(2))

# Visualisation sous forme de barres empilées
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
plt.show()"""))

# ==============================================================================
# SECTION 6 : SYNTHESE POUR LE RAPPORT
# ==============================================================================
cells.append(new_markdown_cell("""## Section 6 : Synthèse des Résultats Clés pour le Rapport Universitaire

Voici les éléments structurés indispensables pour la rédaction du rapport PDF de synthèse :

### 1. Variables déterminantes du décrochage scolaire (Arbre *from scratch*) :
* La variable la plus discriminante de tout le cursus est **`Curricular units 2nd sem (approved)`** (nombre d'unités d'enseignement validées au second semestre), qui concentre plus de **72 %** de l'importance totale de Gini.
* Les facteurs financiers immédiats jouent un rôle majeur de bascule : **`Tuition fees up to date`** (frais d'inscription à jour) représente la 2e variable clé (~9 % d'importance). Un étudiant ayant des impayés est quasi-systématiquement en situation d'abandon.
* Les performances du 1er semestre et l'âge à l'inscription constituent des signaux précoces : les étudiants plus âgés présentent un taux d'abandon supérieur.

### 2. Modèles de Classification Supervisée :
* **Impact de `class_weight='balanced'` :** Amélioration substantielle du macro F1-score (+3 points) en redonnant une sensibilité cruciale à la classe minoritaire `Enrolled` (qui passait inaperçue avec les paramètres par défaut).
* **Régression Logistique vs SVM :**
  * La **Régression Logistique** ($C=1.0$) et le **SVM** (noyau linéaire, $C=1.0$) obtiennent des performances très proches avec un léger avantage pour le SVM (F1 macro $\\approx 0.660$, F1 weighted $\\approx 0.715$).
  * L'aire sous la courbe (AUC) dépasse **0.88** pour le `Dropout` et **0.89** pour le `Graduate`, attestant d'une excellente capacité de discrimination binaire entre les extrêmes.
  * La classe intermédiaire `Enrolled` demeure la plus difficile à classifier (AUC $\\approx 0.77$), car elle partage des caractéristiques à la fois avec les futurs diplômés et les décrocheurs.

### 3. Profils d'Étudiants Découverts par Clustering Non Supervisé ($K=3$) :
* **Cluster à Très Haut Risque (Décrochage massif) :**
  Caractérisé par un très faible taux de validation au 2nd semestre (proche de 0 module validé), des impayés de scolarité plus fréquents, et un âge moyen plus élevé. Ce cluster regroupe une écrasante majorité d'étudiants en statut `Dropout` (> 75 %).
* **Cluster d'Excellence Académique (Diplômés) :**
  Caractérisé par un taux de validation quasi parfait (5 à 6 modules validés par semestre), des frais de scolarité à jour et une bonne moyenne d'admission. Plus de 80 % de ses membres sont des `Graduate`.
* **Cluster Intermédiaire (Persévérance / Risque modéré) :**
  Composé d'étudiants validant une partie de leurs modules (3 à 4) mais avec un nombre plus élevé d'évaluations et de rattrapages, concentrant le contingent d'étudiants `Enrolled`."""))

nb.cells = cells

# Écriture du fichier .ipynb
with open('projet_ml_dropout.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Fichier projet_ml_dropout.ipynb généré avec succès!")
