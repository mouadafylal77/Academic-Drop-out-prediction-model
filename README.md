# Prédiction du Décrochage et de la Réussite Académique

Projet de Machine Learning visant à analyser les facteurs académiques, démographiques et socio-économiques liés à la réussite ou à l'abandon des étudiants, à sélectionner les variables les plus discriminantes et à comparer différentes approches supervisées et non supervisées.

## Jeu de données

Le projet s'appuie sur le jeu de données UCI **"Predict Students' Dropout and Academic Success"** (ID 697) :

- **Volume :** 4 424 étudiants, 36 variables explicatives (aucune valeur manquante, aucun doublon).
- **Variable cible (`Target`) :** 3 classes :
  - `Graduate` : 2 209 étudiants (49,93 %)
  - `Dropout` : 1 421 étudiants (32,12 %)
  - `Enrolled` : 794 étudiants (17,95 %)
- **Source :** chargement automatique via `ucimlrepo` (ID 697), avec repli local sur `data.csv` (séparateur `;`).

## Structure du projet

```text
.
├── projet_ml_dropout.ipynb   # Notebook principal (EDA, modélisation, évaluation, clustering)
├── data.csv                  # Jeu de données local (optionnel si ucimlrepo est accessible)
└── README.md                 # Documentation du projet
```

## Méthodologie

1. **Exploration des données (EDA) :** contrôle de la qualité des données et analyse de la distribution des classes.
2. **Prétraitement et découpage :**
   - Encodage de la cible (`Dropout = 0`, `Enrolled = 1`, `Graduate = 2`).
   - Découpage stratifié Train / Test (80 % / 20 %, `random_state=8`) effectué avant toute mise à l'échelle pour éviter les fuites de données (*data leakage*).
   - Standardisation (`StandardScaler`) appliquée uniquement pour les modèles sensibles aux échelles (Régression Logistique, SVM, K-Means).
3. **Sélection de variables (*from scratch*) :**
   - Implémentation complète d'un Arbre de Décision CART en NumPy/Pandas (`CustomDecisionTree`, critère de Gini, `max_depth=5`, `min_samples_split=20`).
   - Extraction des 10 caractéristiques les plus importantes pour réduire la dimensionnalité des modèles suivants.
4. **Classification supervisée :**
   - Comparaison entre **Régression Logistique** et **SVM** (`SVC(probability=True)`).
   - Gestion du déséquilibre de classes avec `class_weight='balanced'` et optimisation des hyperparamètres par `GridSearchCV` (critère `f1_macro`).
   - Évaluation via F1-score (macro et weighted), matrices de confusion et courbes ROC multiclasses (One-vs-Rest).
5. **Clustering non supervisé (K-Means) :**
   - Évaluation du score de silhouette pour $K \in [2, 8]$ et sélection de $K = 3$ pour correspondre aux trois statuts académiques.
   - Analyse des centroïdes dans leurs unités d'origine et confrontation aux classes réelles via tableaux croisés.

## Résultats principaux

### Variables les plus discriminantes (Arbre de Décision)

Les deux variables ayant le plus fort poids dans la prédiction sont :
- `Curricular units 2nd sem (approved)` : 72,69 % d'importance relative de Gini
- `Tuition fees up to date` : 8,93 % d'importance relative de Gini

Viennent ensuite les volumes d'inscriptions, d'évaluations et de validations au 1er et 2nd semestres, ainsi que l'âge à l'inscription (`Age at enrollment`).

### Comparaison des modèles supervisés (jeu de test, 885 étudiants)

| Modèle | Hyperparamètres retenus | Accuracy | F1 Macro | F1 Weighted |
| :--- | :--- | :---: | :---: | :---: |
| Régression Logistique | `C=1.0`, `class_weight='balanced'` | 0,6983 | 0,6554 | 0,7121 |
| SVM | `kernel='linear'`, `C=1.0`, `class_weight='balanced'` | 0,6994 | 0,6604 | 0,7147 |

L'utilisation de `class_weight='balanced'` améliore le F1-score macro de +3,07 points sur la Régression Logistique par rapport à la configuration par défaut (0,6247 à 0,6554), en améliorant la détection de la classe minoritaire `Enrolled`.

### Profilage non supervisé (K-Means, K = 3)

Le clustering sur les 10 variables sélectionnées met notamment en évidence un groupe à fort risque de décrochage (Cluster 2, composé à 78,16 % d'étudiants `Dropout`) et deux groupes majoritairement orientés vers la réussite (`Graduate` à plus de 64 %).

## Prérequis et exécution

### Dépendances

- Python 3
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `ucimlrepo` (optionnel si `data.csv` est présent à la racine)
- `jupyter`

### Installation et lancement

```bash
# Créer et activer un environnement virtuel
python3 -m venv venv
source venv/bin/activate

# Installer les dépendances
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo jupyter

# Lancer Jupyter Notebook
jupyter notebook projet_ml_dropout.ipynb
```
