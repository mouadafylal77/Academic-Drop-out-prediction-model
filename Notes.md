Notes pour projet fin module ML

Voici le mécanisme complet du fonctionnement d'un **Arbre de Décision**, structuré directement à partir de tes propres définitions et intégrant les corrections apportées :

---

### Mécanisme de travail d'un Arbre de Décision

L'objectif de l'algorithme est de poser une suite ordonnée de questions binaires pertinentes afin de diviser progressivement le dataset en sous-groupes les plus homogènes (purs) possibles.

#### Étape 1 : Mesure de l'impureté initiale ($\text{Impureté}_{\text{avant}}$)

Avant de poser la moindre question sur le groupe d'étudiants actuel, on mesure son niveau de désordre à l'aide d'une unique métrique choisie au départ : l'**indice de Gini** ou l'**Entropie**.

* Plus le groupe est mélangé entre les classes (`Dropout`, `Enrolled`, `Graduate`), plus cet indice est élevé.
* Si le groupe est 100 % pur (une seule classe présente), cet indice vaut **0**.

#### Étape 2 : Recherche de la meilleure question via le Gain d'Information

Pour savoir quelle question poser à cet étage, l'algorithme teste **toutes les caractéristiques (*features*)** et **tous leurs seuils possibles** :

* **Pour une variable binaire** (ex. *Boursier : Oui/Non*) : il teste l'unique séparation possible.
* **Pour une variable numérique/continue** (ex. *Nombre de modules validés*, *Note d'admission*) : il teste plusieurs seuils de coupure (ex.<=0,<=3,<=5).

Pour chaque question candidate, il simule la division en deux sous-groupes (Gauche / Droite), calcule l'impureté moyenne pondérée obtenue (Impureté-après), puis évalue la baisse du désordre grâce au **Gain d'Information** :

**Gain = Impureté_avant- Impureté_après**

La question (couple `variable + seuil`) qui obtient le **Gain maximal** (donc qui minimise le plus l'impureté après séparation) est retenue comme nœud de décision.

#### Étape 3 : Filtrage et répétition récursive

Une fois la meilleure question posée, le groupe est scindé en deux sous-ensembles indépendants (**Gauche** et **Droite**). L'algorithme recommence alors exactement le même processus séparément sur chaque branche :

1. L'impureté de chaque nouveau sous-groupe filtré devient sa propre Impureté_avant.
2. L'algorithme re-teste toutes les variables sur ce sous-groupe (les variables binaires déjà utilisées donneront automatiquement un gain nul et seront ignorées, tandis que les variables continues pourront être re-découpées avec des seuils plus fins).

#### Étape 4 : Conditions d'arrêt et extraction de l'importance des variables

La division récursive s'arrête sur une branche dès que l'une de ces conditions est atteinte :

* Le sous-groupe est **100 % pur** Impureté = 0.
* La **profondeur maximale** fixée (`max_depth`) est atteinte.
* Le nombre d'exemples restants est trop faible (`min_samples_split`) ou aucun gain positif n'est possible.

À la fin de la construction, chaque nœud terminal (feuille) prédit la classe majoritaire de son sous-groupe, et la **somme des Gains pondérés** générés par chaque variable à travers tout l'arbre permet de classer les caractéristiques les plus discriminantes pour la suite du pipeline.

Voici un résumé clair et structuré, basé sur tes explications corrigées, prêt à être copié directement dans tes notes :

---


### Mémo Prétraitement des Données : Encodage & Mise à l'échelle

#### 1. Transformer le texte en chiffres (Encodage)

Les algorithmes ne comprennent que les valeurs numériques.

* **Label Encoding :**
* **Principe :** Attribuer un entier unique (`0, 1, 2...`) à chaque catégorie dans une seule colonne.
* **Dans notre projet :** **OUI (Utilisé)** sur la colonne cible `Target` (`Dropout = 0`, `Enrolled = 1`, `Graduate = 2`).


* **One-Hot Encoding :**
* **Principe :** Créer une nouvelle colonne binaire (`0` ou `1`) pour chaque catégorie afin d'éviter d'imposer un ordre artificiel entre des valeurs sans hiérarchie (ex. villes, filières).
* **Dans notre projet :** **NON (Non utilisé)**, car les variables d'entrée du dataset UCI sont déjà fournies sous forme numérique, et `scikit-learn` exige une cible `y` en 1D (Label Encoding).



---

#### 2. Mettre les variables à la même échelle (Scaling)

Évite qu'une variable à grande échelle (ex. note sur 200) n'écrase le poids des variables binaires (`0` ou `1`) lors du calcul des distances.

* **Standardisation (`StandardScaler`) :**
* **Principe :** Centrer chaque feature autour d'une moyenne de **0** avec un écart-type de **1** . Les valeurs se situent généralement autour de $[-3, +3].
* **Dans notre projet :** **OUI (Utilisé)** avant **SVM**, **Régression Logistique** et **K-means** (car ils utilisent des distances géométriques et produits scalaires). *Non appliqué à l'Arbre de Décision, qui est insensible aux échelles.*


* **Normalisation (`MinMaxScaler`) :**
* **Principe :** Compresser toutes les valeurs d'une feature strictement dans l'intervalle **$[0, 1]$** .
* **Dans notre projet :** **NON (Non utilisé)**, car cette méthode est trop sensible aux valeurs extrêmes (*outliers*) comparée à la standardisation.



---

#### 3. Reproductibilité du découpage (`random_state`)

* **Principe :** Fixer la graine du générateur aléatoire (`random_state=42`, choix arbitraire) lors du découpage Train/Test (`80 % / 20 %`) et de l'initialisation de K-means.
* **Dans notre projet :** **OUI (Utilisé)** pour garantir que la Régression Logistique et le SVM soient entraînés et évalués sur **exactement les mêmes étudiants**, assurant une comparaison équitable.
