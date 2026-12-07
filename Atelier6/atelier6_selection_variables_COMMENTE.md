# Atelier 6 : Sélection de variables pour un modèle de gestion d'actifs (version expliquée et commentée)

**Public** : participants gérants d'actifs, analystes, data analysts (niveau intermédiaire en Python)
**Durée** : 1 journée (environ 6 h 30)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : Atelier 1 (pandas), Atelier 4 (outliers), Atelier 5 (préparation des données)

**Contexte fil rouge** : l'équipe data d'un gérant d'actifs européen dispose de **20 variables sur 1 500 fonds** (performance, risque, frais, ESG, taille, bruit, doublons) pour prédire si un fonds aura une **collecte nette positive** le trimestre suivant. Toutes ne sont pas utiles : certaines sont redondantes, constantes, purement aléatoires, ou pire, contiennent des informations de l'avenir. L'objectif est de garder les variables qui apportent du **signal**, de façon **stable** et **explicable**.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les seuils (corrélation 0,9, nombre de variables retenues) sont pédagogiques.

## Comment lire cet atelier

- **Avant chaque code** : un encadré « Avant de coder » explique l'idée avec des mots simples, sans formule, et un exemple de gestion d'actifs.
- **Dans chaque code** : chaque ligne importante est commentée (le texte après `#` dit ce que fait la ligne).
- **Après chaque code** : une rubrique « Ce que vous devez constater » donne la lecture du résultat.

# À quoi sert la sélection de variables ?

## L'idée en une image

Imaginez que vous deviez prédire la collecte d'un fonds. On vous remet **20 dossiers** : 6 contiennent de vraies informations (performance, frais, note ESG...), les autres sont des **doublons** (la même performance en pourcentage et en points de base), des **pages blanches** (une variable qui vaut toujours 1) ou du **bruit** (des chiffres tirés au hasard). Si vous lisez tout, vous allez perdre du temps, et vous risquez de **tirer des conclusions sur des coïncidences** : sur 1 500 fonds, une variable aléatoire peut paraître « liée » à la collecte par pur hasard.

**Sélectionner les variables, c'est ne garder que les dossiers qui apportent du signal.**

## Les 6 raisons de sélectionner

| Raison | Explication | Exemple en gestion d'actifs |
|---|---|---|
| **1. Limiter le surapprentissage** | un modèle avec trop de variables **apprend par cœur** les particularités des données d'entraînement (y compris le bruit) et se trompe sur de nouveaux fonds | un modèle brillant sur 2023 et décevant sur 2024 |
| **2. Gagner en lisibilité** | on peut expliquer un modèle à 6 variables à un comité ; pas un modèle à 200 | « la collecte dépend de la performance, des frais et de la note ESG » |
| **3. Réduire les coûts** | chaque variable doit être **collectée, contrôlée, nettoyée et stockée** chaque mois | une donnée ESG achetée à un fournisseur coûte chaque année |
| **4. Faciliter la maintenance** | moins de variables, moins de risques de **panne** ou de **dérive** en production | une source de données qui change de format |
| **5. Éviter les doublons** | deux variables presque identiques perturbent l'interprétation d'un modèle linéaire (on ne sait plus laquelle compte) | performance en % et en points de base |
| **6. Détecter les variables « interdites »** | certaines variables contiennent une **information de l'avenir** (fuite de données) : elles rendent le modèle excellent... et inutilisable | le flux réel du trimestre suivant n'est pas connu au moment de prédire |

## Le principe de parcimonie

À performance égale, **on préfère toujours le modèle le plus simple**. C'est la règle de la **parcimonie** : un modèle à 6 variables qui prédit aussi bien qu'un modèle à 20 est meilleur, car il est plus stable, moins cher et plus facile à expliquer.

# Les méthodes de sélection

Il existe trois grandes familles. Toutes visent le même but, avec des stratégies différentes.

| Famille | Principe en mots simples | Méthodes vues dans l'atelier | Avantage | Limite |
|---|---|---|---|---|
| **Filtre** | on note chaque variable **individuellement**, sans modèle, comme un tri préalable | variance, corrélation entre variables, test F, information mutuelle | rapide, simple, lisible | ignore les interactions entre variables |
| **Wrapper** (« emballage ») | on **teste des combinaisons** de variables avec un modèle et on garde la meilleure | RFE, RFECV, sélection séquentielle | tient compte du modèle et des combinaisons | coûteux, risque de surapprentissage |
| **Embedded** (« intégrée ») | la sélection se fait **pendant l'entraînement** du modèle | régression L1 (Lasso), importance d'une forêt, importance par permutation | bon compromis | dépend du modèle choisi |

## Chaque méthode en une phrase

| Méthode | Comment elle choisit | Analogie |
|---|---|---|
| **Variable constante** | on supprime les variables qui ne varient jamais ou presque | un questionnaire où tout le monde répond pareil ne distingue personne |
| **Corrélation entre variables** | si deux variables sont presque identiques, on n'en garde qu'une | deux collègues qui disent toujours la même chose : un suffit |
| **Test F** | on mesure le **lien linéaire** de chaque variable avec la cible : plus le score est élevé, plus le lien est fort | on note chaque candidat sur un critère unique |
| **Information mutuelle** | même idée que le test F, mais détecte aussi les liens **non linéaires** | on regarde si connaître la variable réduit l'incertitude sur la cible |
| **RFE** (élimination récursive) | on entraîne un modèle, on **retire la variable la moins utile**, on recommence jusqu'au nombre voulu | une élimination, comme dans un concours : à chaque tour, le dernier sort |
| **RFECV** | un RFE qui choisit **lui-même le bon nombre de variables** par validation croisée | un concours qui décide aussi du nombre de finalistes |
| **Sélection séquentielle** | on **ajoute** les variables **une à une**, en gardant celle qui améliore le plus le modèle | composer une équipe en recrutant le meilleur joueur disponible à chaque tour |
| **Régression L1 (Lasso)** | le modèle est **pénalisé** quand il utilise trop de variables : il met à zéro celles qui servent peu | un budget limité qui oblige à choisir ses dépenses |
| **Importance d'une forêt** | une forêt d'arbres de décision indique combien chaque variable a servi à découper les données | on compte combien de fois chaque expert a été consulté |
| **Importance par permutation** | on **mélange** une variable sur le jeu de test : si la performance chute, la variable compte | on retire un joueur de l'équipe pour voir si elle perd |
| **Bootstrap (stabilité)** | on refait la sélection sur 50 versions légèrement différentes des données : une bonne variable est toujours choisie | refaire une enquête sur plusieurs échantillons pour voir si le résultat tient |
| **Consensus** | on ne garde que les variables choisies par **plusieurs méthodes** | demander l'avis de plusieurs experts |

## Comment lire la performance d'un modèle : l'AUC et la validation croisée

Pour comparer les stratégies, nous utilisons deux notions que l'on retrouvera dans tout l'atelier :

- **L'AUC** est un score de **0,5 à 1** qui mesure la capacité du modèle à **classer** les fonds : on tire au hasard un fonds qui a eu une collecte positive et un fonds qui a eu une collecte négative ; l'AUC est la probabilité que le modèle donne le score le plus élevé au premier. **0,5 = hasard** (aucune utilité), **1 = classement parfait**. Un AUC de 0,78 signifie que dans environ 78 % des paires, le modèle classe correctement.
- **La validation croisée** (5 plis) découpe le train en 5 parts : le modèle s'entraîne sur 4 parts et se teste sur la 5e, 5 fois de suite en changeant de part. On obtient 5 scores, dont on regarde la **moyenne** (le niveau) et l'**écart-type** (la stabilité, voir l'atelier 2). C'est une façon fiable de mesurer sans toucher au jeu de test final.

## Objectifs pédagogiques

1. Expliquer pourquoi sélectionner des variables : surapprentissage, lisibilité, coût, maintenance.
2. Éliminer les variables constantes, quasi constantes et fortement corrélées (méthodes de **filtre** sans cible).
3. Classer les variables selon leur lien avec la cible : test F (`f_classif`) et information mutuelle (`mutual_info_classif`).
4. Appliquer des méthodes **wrapper** : `RFE`, `RFECV`, `SequentialFeatureSelector`.
5. Appliquer des méthodes **embedded** : régression logistique L1, importance d'une forêt aléatoire, importance par permutation.
6. Repérer et éviter la **fuite de données** (variable issue du futur) et le **biais de sélection** (sélectionner avant la validation croisée).
7. Mesurer la **stabilité** d'une sélection (bootstrap) et construire un consensus entre méthodes.
8. Comparer des stratégies avec une validation rigoureuse et justifier un choix de variables.

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place, génération des données et démonstration de l'utilité | 40 min |
| 1 | Méthodes de filtre | 85 min |
| 2 | Méthodes wrapper | 65 min |
| 3 | Méthodes embedded | 75 min |
| 4 | Pièges : fuite de données et biais de sélection | 55 min |
| 5 | Stabilité et consensus | 40 min |
| 6 | Mini-projet : comparaison de stratégies | 50 min |
| 7 | QCM et bilan | 15 min |

# Module 0 : Mise en place

## Avant de coder

**Que va-t-on fabriquer ?** 1 500 fonds décrits par **20 variables**. Les variables sont construites exprès pour illustrer chaque situation :

| Type | Variables | Rôle dans l'atelier |
|---|---|---|
| **Signal** (6 variables utiles) | `perf_1a_pct`, `perf_3a_ann_pct`, `frais_pct`, `esg_score`, `volatilite_pct`, `tracking_error_pct` | ce que la sélection doit retrouver |
| **Doublons déguisés** | `perf_1a_bps` (la performance en points de base), `volatilite_ann_pct` (volatilité presque identique), `log_encours` (transformation de l'encours), `sri` (dérivé de la volatilité) | variables redondantes à éliminer |
| **Autres variables** | `encours_meur`, `anciennete_ans` | sans lien direct avec la cible |
| **Bruit pur** | `bruit_1` à `bruit_6` | des nombres tirés au hasard : aucune utilité |
| **Constante et quasi constante** | `flag_ucits` (toujours 1), `part_eur` (1 dans 99,5 % des cas) | ne distinguent aucun fonds |

**La cible** `collecte_positive` est tirée au hasard, mais la probabilité dépend des **6 variables de signal** (plus de collecte si bonne performance, frais bas, bonne note ESG, faible volatilité, faible tracking error). La sélection devrait donc retrouver ces 6 variables.

**La séparation train/test.** Comme à l'atelier 5, on met de côté 30 % des fonds (le **test**) pour évaluer honnêtement. La **standardisation** (`StandardScaler`) met toutes les variables à la même échelle (moyenne 0, écart-type 1) : indispensable pour comparer des coefficients ; elle est apprise sur le train seulement.

```python
import numpy as np                                      # NumPy : calcul numérique et tirages aléatoires
import pandas as pd                                     # pandas : tableaux de données
import matplotlib.pyplot as plt                         # matplotlib : graphiques
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold   # séparation train/test et validation croisée
from sklearn.preprocessing import StandardScaler        # mise à l'échelle des variables
from sklearn.pipeline import Pipeline                   # enchaînement d'étapes (standardiser, sélectionner, modéliser)
from sklearn.linear_model import LogisticRegression     # modèle de classification simple (oui/non)
from sklearn.ensemble import RandomForestClassifier     # forêt aléatoire : un ensemble d'arbres de décision
from sklearn.feature_selection import (VarianceThreshold, SelectKBest, f_classif, mutual_info_classif,
                                       RFE, RFECV, SequentialFeatureSelector, SelectFromModel)   # les outils de sélection
from sklearn.inspection import permutation_importance   # importance par permutation
from sklearn.metrics import roc_auc_score               # le score AUC

rng = np.random.default_rng(42)                         # graine : résultats reproductibles
```

```python
n = 1500                                                # nombre de fonds
perf_1a = rng.normal(5, 4, n)                           # performance à 1 an : moyenne 5 %, écart-type 4 %
volatilite = np.abs(rng.normal(9, 5, n))                # volatilité (toujours positive)
encours = rng.lognormal(6.3, 0.9, n)                    # encours en M EUR (asymétrique)

df = pd.DataFrame({
    "perf_1a_pct": perf_1a,
    "perf_3a_ann_pct": 0.5 * perf_1a + rng.normal(3, 2, n),              # performance à 3 ans : liée à celle à 1 an
    "volatilite_pct": volatilite,
    "frais_pct": np.clip(rng.normal(1.0, 0.35, n), 0.1, None),           # frais (au moins 0,1 %)
    "esg_score": np.clip(rng.normal(4, 1.5, n), 1, 7),                    # note ESG de 1 à 7 (7 = meilleur)
    "sri": np.clip(np.round(volatilite / 3) + 1, 1, 7),                   # indicateur de risque : dérivé de la volatilité
    "encours_meur": encours,
    "anciennete_ans": rng.integers(1, 26, n).astype(float),
    "tracking_error_pct": np.abs(rng.normal(2, 1, n)),
})
# Doublons déguisés (redondance)
df["perf_1a_bps"] = df["perf_1a_pct"] * 100 + rng.normal(0, 5, n)          # même information en points de base, avec un petit bruit
df["volatilite_ann_pct"] = df["volatilite_pct"] + rng.normal(0, 0.3, n)    # presque identique à la volatilité
df["log_encours"] = np.log(df["encours_meur"])                             # transformation monotone de l'encours
# Bruit pur
for i in range(1, 7):                                                      # six colonnes de nombres aléatoires
    df[f"bruit_{i}"] = rng.normal(0, 1, n)
# Constante et quasi constante
df["flag_ucits"] = 1                                                       # vaut toujours 1
df["part_eur"] = (rng.random(n) < 0.995).astype(int)                       # vaut 1 dans 99,5 % des cas

# Cible : collecte nette positive, expliquée par 6 variables seulement
score = (0.12 * (df["perf_1a_pct"] - 5) + 0.15 * (df["perf_3a_ann_pct"] - 5.5)
         - 1.6 * (df["frais_pct"] - 1) + 0.40 * (df["esg_score"] - 4)
         - 0.08 * (df["volatilite_pct"] - 9) - 0.6 * (df["tracking_error_pct"] - 2))   # « attractivité » du fonds
y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-score))).astype(int), name="collecte_positive")   # plus le score est haut, plus la collecte positive est probable

features = df.columns.tolist()                                             # la liste des 20 variables
print(len(features), "variables |", "taux de collecte positive :", round(y.mean(), 3))

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=42, stratify=y)   # 70 % train, 30 % test, mêmes proportions de la cible
scaler = StandardScaler().fit(X_train)                                     # échelle apprise sur le train uniquement
Xs_train = pd.DataFrame(scaler.transform(X_train), columns=features, index=X_train.index)   # train standardisé
Xs_test = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)      # test standardisé avec l'échelle du train
```

**Ce que vous devez constater** : 20 variables et un taux de collecte positive de **47,7 %** (proche d'un pile ou face : la cible est équilibrée). Le train compte 1 050 fonds et le test 450.

### Exercice 0.2 : démontrer l'utilité de la sélection

**Avant de coder.** Vérifions concrètement l'intérêt de sélectionner. Nous entraînons une régression logistique avec **toutes les variables** (20) puis avec **les 6 variables de signal**, en variant la **taille de l'échantillon d'entraînement** (60, 150 et 500 fonds). À chaque fois, nous mesurons l'AUC sur le **train** (ce que le modèle a appris) et sur le **test** (sa vraie performance). L'**écart** entre les deux est le signe du **surapprentissage** : plus il est grand, plus le modèle a « appris par cœur » au lieu de comprendre. Pour avoir un résultat fiable, on répète chaque tirage 20 fois et on fait la moyenne.

1. Définissez la liste des 6 variables de signal.
2. Pour chaque taille d'échantillon, entraînez le modèle avec toutes les variables, puis avec le signal seul.
3. Comparez l'AUC train, l'AUC test et l'écart.

<details><summary>Correction</summary>

```python
signal = ["perf_1a_pct", "perf_3a_ann_pct", "frais_pct", "esg_score", "volatilite_pct", "tracking_error_pct"]   # les 6 variables utiles

def evaluer(cols, taille, repetitions=20):
    """AUC moyen sur le train et sur le test, pour un modèle entraîné sur `taille` fonds."""
    auc_tr, auc_te = [], []
    for graine in range(repetitions):                                              # on répète pour moyenner le hasard du tirage
        echant = X_train.sample(taille, random_state=graine)                       # un petit échantillon d'entraînement tiré au hasard
        y_ech = y_train.loc[echant.index]                                          # sa cible
        modele = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])   # standardisation + régression logistique
        modele.fit(echant[cols], y_ech)                                            # entraînement
        auc_tr.append(roc_auc_score(y_ech, modele.predict_proba(echant[cols])[:, 1]))        # AUC sur les données d'entraînement
        auc_te.append(roc_auc_score(y_test, modele.predict_proba(X_test[cols])[:, 1]))       # AUC sur le test
    return np.mean(auc_tr), np.mean(auc_te)

lignes = []
for taille in [60, 150, 500]:                                                      # trois tailles d'échantillon
    for nom, cols in [("20 variables", features), ("6 variables de signal", signal)]:
        a_tr, a_te = evaluer(cols, taille)                                         # AUC train et test
        lignes.append({"taille_train": taille, "variables": nom, "auc_train": a_tr,
                       "auc_test": a_te, "écart (surapprentissage)": a_tr - a_te})
print(pd.DataFrame(lignes).round(3).to_string(index=False))
# Avec peu de fonds, le modèle à 20 variables s'adapte au bruit : bon sur le train, moins bon sur le test.
# Le modèle à 6 variables a un écart plus faible et généralise mieux.
```

</details>

**Ce que vous devez constater**

| Taille du train | Variables | AUC train | AUC test | Écart |
|---|---|---|---|---|
| 60 fonds | 20 | 0,908 | 0,725 | **0,183** |
| 60 fonds | 6 de signal | 0,847 | 0,770 | 0,078 |
| 150 fonds | 20 | 0,833 | 0,761 | 0,071 |
| 150 fonds | 6 de signal | 0,806 | 0,787 | 0,019 |
| 500 fonds | 20 | 0,793 | 0,786 | 0,007 |
| 500 fonds | 6 de signal | 0,784 | 0,797 | -0,013 |

Avec **60 fonds**, le modèle à 20 variables a **appris par cœur** : 0,91 d'AUC sur le train mais seulement 0,73 sur le test (écart de 0,18). Le modèle à 6 variables obtient un **meilleur AUC test (0,77)** avec un écart de 0,08. Quand les données sont abondantes (500 fonds), l'écart disparaît : **la sélection est d'autant plus utile que l'échantillon est petit par rapport au nombre de variables**. Elle apporte aussi la lisibilité et la réduction des coûts, même quand le gain de performance est faible (voir le mini-projet).

# Module 1 : Méthodes de filtre

## Avant de coder

**Le principe du filtre.** On évalue les variables **une par une**, sans entraîner de modèle final. C'est la première passe, comme un tri préalable des dossiers. Deux familles :

1. **Les filtres sans cible** : on regarde les variables **entre elles** (variance, corrélation). Ils éliminent les variables constantes et les doublons. On n'a pas besoin de la cible.
2. **Les filtres avec cible** : on mesure le **lien de chaque variable avec la cible** (test F, information mutuelle) pour les classer.

**À quoi ressemble une variable inutile ?**
- **Constante** : elle vaut toujours la même chose, donc elle ne distingue aucun fonds.
- **Quasi constante** : 99 % des fonds ont la même valeur : elle ne distingue presque personne.
- **Redondante** : elle répète une autre variable (corrélation proche de 1).

### Exercice 1.1 : variables constantes et quasi constantes

**Avant de coder.** Trois contrôles :
1. `nunique()` compte le nombre de valeurs différentes de chaque colonne : une seule valeur = **constante** ;
2. la **part de la valeur la plus fréquente** : au-dessus de 99 %, la variable est **quasi constante** ;
3. `VarianceThreshold` supprime les variables dont la **variance** (la dispersion au carré, voir l'écart-type de l'atelier 2) est inférieure à un seuil. **Attention** : si on standardise d'abord, toutes les variables non constantes ont la même variance (1) et ce test ne distingue plus rien.

1. Repérez les variables à une seule valeur.
2. Repérez celles dont la modalité dominante dépasse 99 % des lignes.
3. Testez `VarianceThreshold` sur les données brutes puis standardisées.

<details><summary>Correction</summary>

```python
nuniq = X_train.nunique()                                                          # nombre de valeurs distinctes par colonne
print("Constantes :", nuniq[nuniq == 1].index.tolist())                             # colonnes n'ayant qu'une seule valeur

part_dominante = X_train.apply(lambda s: s.value_counts(normalize=True).iloc[0])    # pour chaque colonne : fréquence de la valeur la plus fréquente
quasi = part_dominante[part_dominante > 0.99].index.tolist()                       # colonnes où une valeur domine à plus de 99 %
print("Quasi constantes (> 99 %) :", quasi)

vt_brut = VarianceThreshold(threshold=0).fit(X_train)                              # seuil 0 : ne retire que les variables à variance nulle
print("Supprimées (brut) :", X_train.columns[~vt_brut.get_support()].tolist())      # ~ inverse le masque : on affiche les colonnes retirées

vt_std = VarianceThreshold(threshold=0.01).fit(Xs_train)                           # même test sur les données standardisées
print("Supprimées (standardisé, seuil 0.01) :", Xs_train.columns[~vt_std.get_support()].tolist())
# Après standardisation, toutes les variables non constantes ont une variance de 1 : le seuil de variance
# ne distingue plus rien. VarianceThreshold s'utilise sur les données brutes, ou on applique la règle
# de la fréquence dominante pour les variables binaires.
```

</details>

**Ce que vous devez constater** : `flag_ucits` est constante (une seule valeur). `part_eur` est **quasi constante** (99,5 % de 1) mais n'est pas supprimée par `VarianceThreshold`, car sa variance n'est pas exactement nulle : il faut la règle de la **fréquence dominante** pour la repérer. Sur données standardisées, le seuil de variance ne distingue toujours que la constante.

### Exercice 1.2 : variables fortement corrélées

**Avant de coder.** La **corrélation** (voir l'atelier 3) mesure à quel point deux variables évoluent ensemble : proche de 1 (en valeur absolue), les deux variables disent presque la même chose. On calcule la matrice de corrélation, on l'affiche sous forme de carte de couleurs (`plt.imshow`) puis on écrit une fonction qui liste les **paires** dépassant un seuil (0,9). Pour ne pas compter chaque paire deux fois (A-B et B-A), on ne parcourt que le triangle supérieur de la matrice.

1. Calculez et affichez la matrice de corrélation (valeur absolue).
2. Écrivez `paires_correlees(X, seuil=0.9)`.
3. Quelles paires trouvez-vous ? Lesquelles sont attendues ?

<details><summary>Correction</summary>

```python
corr = X_train.drop(columns=["flag_ucits"]).corr().abs()      # corrélation en valeur absolue ; flag_ucits est constante : sa corrélation n'est pas définie

plt.figure(figsize=(8, 7))                                    # figure
plt.imshow(corr, cmap="viridis")                              # carte de couleurs : jaune = corrélation proche de 1
plt.xticks(range(len(corr)), corr.columns, rotation=90)       # noms des colonnes en bas
plt.yticks(range(len(corr)), corr.columns)                    # noms des colonnes à gauche
plt.colorbar(label="|corrélation|")                           # légende des couleurs
plt.title("Matrice de corrélation")                           # titre
plt.tight_layout()                                            # marges
plt.show()                                                    # affiche

def paires_correlees(X, seuil=0.9):
    """Renvoie les paires de variables dont |corrélation| dépasse le seuil."""
    c = X.corr().abs()                                        # matrice de corrélation absolue
    lignes = []                                               # liste des paires trouvées
    for i, a in enumerate(c.columns):                         # pour chaque variable a
        for b in c.columns[i + 1:]:                           # pour chaque variable b qui la suit : chaque paire n'est vue qu'une fois
            if c.loc[a, b] > seuil:                           # si la corrélation dépasse le seuil
                lignes.append((a, b, round(c.loc[a, b], 3)))  # on mémorise la paire
    return pd.DataFrame(lignes, columns=["var_a", "var_b", "corr"]).sort_values("corr", ascending=False)

print(paires_correlees(X_train.drop(columns=["flag_ucits"])))
# Attendu : perf_1a_pct / perf_1a_bps, volatilite_pct / volatilite_ann_pct (doublons créés).
# Aussi sri / volatilite_pct, car le SRI est construit à partir de la volatilité.
```

</details>

**Ce que vous devez constater** : 4 paires dépassent 0,9 : `perf_1a_pct` / `perf_1a_bps` (corrélation de **1,000**, c'est la même information à un facteur 100 près), `volatilite_pct` / `volatilite_ann_pct` (0,998), `volatilite_pct` / `sri` (0,979) et `sri` / `volatilite_ann_pct` (0,977). Les performances à 1 an et à 3 ans, bien que liées, restent sous le seuil.

### Exercice 1.3 : supprimer les variables redondantes

**Avant de coder.** Pour chaque paire corrélée, on supprime **la seconde** variable (selon l'ordre des colonnes). `np.triu(..., k=1)` isole le triangle supérieur de la matrice (sans la diagonale) ; `.where(...)` ne garde que ces cases ; une colonne est à supprimer si elle contient une corrélation supérieure au seuil. Attention : **l'ordre des colonnes décide laquelle on garde**. En pratique, on choisit de garder la variable la plus interprétable (la performance en %, pas en points de base) ou la moins coûteuse.

Écrivez `supprimer_correlees(X, seuil=0.9)` et appliquez-la.

<details><summary>Correction</summary>

```python
def supprimer_correlees(X, seuil=0.9):
    """Renvoie la liste des colonnes à supprimer (la seconde de chaque paire corrélée)."""
    c = X.corr().abs()                                                  # corrélation absolue
    haut = c.where(np.triu(np.ones(c.shape), k=1).astype(bool))         # on garde le triangle supérieur sans la diagonale
    return [col for col in haut.columns if (haut[col] > seuil).any()]   # colonnes ayant au moins une corrélation > seuil avec une colonne précédente

sans_constantes = [f for f in features if f not in ["flag_ucits", "part_eur"]]   # on retire d'abord les constantes et quasi constantes
a_supprimer = supprimer_correlees(X_train[sans_constantes])                       # colonnes redondantes
print("À supprimer :", a_supprimer)

features_propres = [f for f in sans_constantes if f not in a_supprimer]           # les variables restantes
print(len(features), "->", len(features_propres), "variables")
# L'ordre compte : on garde la première de la paire. Pour choisir, privilégier la variable la plus
# interprétable (perf_1a_pct plutôt que perf_1a_bps), la moins coûteuse à obtenir, ou la plus liée à la cible.
```

</details>

**Ce que vous devez constater** : les variables à supprimer sont `sri`, `perf_1a_bps` et `volatilite_ann_pct`. On passe de **20 à 15 variables** : 2 constantes ou quasi constantes retirées, puis 3 doublons. `volatilite_pct` est conservée parce qu'elle précède ses doublons dans l'ordre des colonnes.

### Exercice 1.4 : classer les variables selon la cible

**Avant de coder.** Deux scores pour mesurer le lien de chaque variable avec la cible :

| Score | Ce qu'il mesure | Lecture |
|---|---|---|
| **Test F** (`f_classif`) | l'écart entre la valeur moyenne de la variable chez les fonds à collecte positive et chez ceux à collecte négative, par rapport à la dispersion. Mesure un lien **linéaire** | plus le score F est élevé, plus la variable discrimine. La **p-value** donne la probabilité que ce lien soit dû au hasard : plus elle est petite (par exemple moins de 0,05), plus le lien est fiable |
| **Information mutuelle** (`mutual_info_classif`) | la quantité d'information que la variable apporte sur la cible. Détecte aussi les liens **non linéaires** | 0 = aucune information ; plus c'est haut, plus la variable informe |

On les calcule sur les variables propres du train standardisé, puis on les trie et on les trace.

1. Calculez le score F et la p-value.
2. Calculez l'information mutuelle.
3. Affichez un tableau trié et tracez les scores F.
4. Où se situent les variables de bruit ?

<details><summary>Correction</summary>

```python
f_scores, f_pvalues = f_classif(Xs_train[features_propres], y_train)           # score F et p-value de chaque variable
mi_scores = mutual_info_classif(Xs_train[features_propres], y_train, random_state=42)   # information mutuelle (graine fixée : méthode aléatoire)

scores = pd.DataFrame({"F": f_scores, "p_value": f_pvalues, "info_mutuelle": mi_scores},
                      index=features_propres).sort_values("F", ascending=False)   # tableau trié du plus au moins informatif
print(scores.round(4))

scores["F"].plot(kind="barh", title="Score F par variable").invert_yaxis()      # barres horizontales ; invert_yaxis met la meilleure en haut
plt.tight_layout()                                                              # marges
plt.show()                                                                      # affiche
# Les 6 variables de signal remontent en tête avec des p-values très faibles.
# Les variables bruit_x ont des scores faibles. Avec 6 variables de bruit, une p-value autour de 0,02 peut
# apparaître par hasard : d'où l'intérêt de la correction pour tests multiples et du consensus.
# L'information mutuelle est plus bruitée que le test F sur de petits effets : à utiliser en complément.
```

</details>

**Ce que vous devez constater** : les **6 variables de signal sont en tête**, avec des scores F de 23 à 64 (`esg_score` 64,5 ; `frais_pct` 55,9 ; `tracking_error_pct` 50,0 ; `perf_3a_ann_pct` 46,7 ; `perf_1a_pct` 44,0 ; `volatilite_pct` 23,4) et des p-values pratiquement nulles. Les variables de bruit ont un score F inférieur à 6. **Exception instructive** : `bruit_4` a une p-value de 0,02, soit un faux signal dû au hasard. L'information mutuelle est plus bruitée : `anciennete_ans` (0,028) y dépasse `perf_1a_pct` (0,015).

### Exercice 1.5 : choisir k, le nombre de variables à garder

**Avant de coder.** `SelectKBest(f_classif, k)` garde les **k meilleures variables** selon le score F. Comment choisir k ? On teste k = 1, 2, 3... et on mesure l'AUC en **validation croisée**. Point important : la sélection est placée **dans un `Pipeline`**, donc **refaite à l'intérieur de chaque pli** : sinon la sélection « verrait » les données de validation et l'AUC serait trop optimiste (c'est le **biais de sélection**, voir le module 4).

**Règle de parcimonie (règle de l'écart-type).** Plutôt que de prendre le k qui donne le meilleur AUC, on prend **le plus petit k dont l'AUC reste dans l'écart-type du meilleur** : cela revient à dire « au-delà, la différence n'est pas significative, donc on préfère le modèle le plus simple ».

<details><summary>Correction</summary>

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)                  # 5 plis, mélangés, en conservant les proportions de la cible
resultats = []
for k in range(1, len(features_propres) + 1):                                    # on teste k = 1, 2, ... jusqu'à toutes les variables
    pipe = Pipeline([("scale", StandardScaler()),                                # étape 1 : standardiser
                     ("sel", SelectKBest(f_classif, k=k)),                       # étape 2 : garder les k meilleures (refait dans chaque pli)
                     ("clf", LogisticRegression(max_iter=1000))])                # étape 3 : modèle
    auc = cross_val_score(pipe, X_train[features_propres], y_train, cv=cv, scoring="roc_auc")   # 5 AUC, un par pli
    resultats.append({"k": k, "auc_moyen": auc.mean(), "auc_std": auc.std()})    # moyenne et dispersion
res_k = pd.DataFrame(resultats).set_index("k")

res_k["auc_moyen"].plot(marker="o", title="AUC en validation croisée selon k")   # courbe de l'AUC selon k
plt.ylabel("AUC")                                                                # axe vertical
plt.show()                                                                       # affiche
meilleur = res_k["auc_moyen"].idxmax()                                           # k qui donne le meilleur AUC
seuil = res_k.loc[meilleur, "auc_moyen"] - res_k.loc[meilleur, "auc_std"]        # meilleur AUC moins un écart-type
k_parcimonieux = res_k[res_k["auc_moyen"] >= seuil].index.min()                  # plus petit k au-dessus de ce seuil
print(f"k optimal = {meilleur} | k parcimonieux = {k_parcimonieux}")
# Au-delà de quelques variables, l'AUC plafonne : ajouter des variables n'apporte plus rien.
# On retient le plus petit k dont l'AUC reste dans l'écart-type du meilleur.
```

</details>

**Ce que vous devez constater** : le meilleur AUC est obtenu pour **k = 6**, mais avec la règle de parcimonie, **k = 4** suffit : au-delà de 4 variables, le gain est inférieur à l'écart-type de la validation croisée (environ 0,03).

# Module 2 : Méthodes wrapper

## Avant de coder

**Le principe.** Les filtres notent chaque variable seule. Mais deux variables peu utiles isolément peuvent être très utiles **ensemble**. Les méthodes wrapper utilisent donc **un vrai modèle** pour évaluer des **sous-ensembles** de variables.

| Méthode | Fonctionnement | Analogie |
|---|---|---|
| **RFE** (*Recursive Feature Elimination*) | on entraîne le modèle avec toutes les variables, on **retire la moins importante**, on réentraîne, et ainsi de suite jusqu'à n'en garder que le nombre voulu | une élimination à chaque tour : le dernier du classement sort |
| **RFECV** | un RFE qui teste **tous les nombres de variables** par validation croisée et renvoie le meilleur | un concours qui décide lui-même du nombre de finalistes |
| **SequentialFeatureSelector** (*forward*) | on part de zéro variable et on **ajoute** à chaque tour celle qui améliore le plus l'AUC en validation croisée | on recrute le meilleur joueur disponible, un par un |

**Coût.** Un wrapper entraîne **beaucoup de modèles** : il est plus lent qu'un filtre. À réserver à un nombre de variables raisonnable.

### Exercice 2.1 : RFE

**Avant de coder.** `RFE(modèle, n_features_to_select=6)` retire les variables une à une jusqu'à en garder 6. Après `fit`, `support_` indique les variables retenues (vrai/faux) et `ranking_` le **rang d'élimination** : rang 1 = retenue ; plus le rang est élevé, plus la variable a été éliminée tôt.

Listez les variables retenues et le classement.

<details><summary>Correction</summary>

```python
rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=6)                # élimination récursive jusqu'à 6 variables
rfe.fit(Xs_train[features_propres], y_train)                                       # apprentissage sur le train standardisé

classement = pd.DataFrame({"retenue": rfe.support_, "rang": rfe.ranking_},
                          index=features_propres).sort_values("rang")              # tableau : variable retenue ou non, et son rang
print(classement)
retenues_rfe = classement.index[classement["retenue"]].tolist()                    # liste des 6 variables retenues
print("RFE :", retenues_rfe)
# rang 1 = retenue. Les rangs croissants indiquent l'ordre d'élimination (plus le rang est élevé, plus la variable a été éliminée tôt).
```

</details>

**Ce que vous devez constater** : le RFE retrouve **exactement les 6 variables de signal** (rang 1). Les variables éliminées en dernier sont `bruit_4` (rang 2) et `bruit_2` (rang 3), les premières éliminées sont les plus inutiles.

### Exercice 2.2 : RFECV

**Avant de coder.** `RFECV` trouve automatiquement le **nombre optimal de variables** : pour chaque nombre de variables possible, il mesure l'AUC par validation croisée. On trace ensuite l'AUC en fonction du nombre de variables.

<details><summary>Correction</summary>

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)                    # validation croisée à 5 plis
rfecv = RFECV(LogisticRegression(max_iter=1000), step=1, cv=cv,                    # step=1 : on retire une variable à la fois
              scoring="roc_auc", min_features_to_select=1)                         # critère : AUC ; au moins 1 variable
rfecv.fit(Xs_train[features_propres], y_train)                                     # apprentissage

print("Nombre optimal :", rfecv.n_features_)                                       # nombre de variables retenues
print("Variables :", Xs_train[features_propres].columns[rfecv.support_].tolist())  # lesquelles

scores_cv = rfecv.cv_results_["mean_test_score"]                                   # AUC moyen pour chaque nombre de variables
plt.plot(range(1, len(scores_cv) + 1), scores_cv, marker="o")                      # courbe
plt.xlabel("Nombre de variables")                                                  # axe horizontal
plt.ylabel("AUC (validation croisée)")                                             # axe vertical
plt.title("RFECV")                                                                 # titre
plt.show()                                                                         # affiche
# RFECV renvoie le maximum de la courbe, qui peut être légèrement trop généreux : appliquer ensuite la règle de parcimonie.
```

</details>

**Ce que vous devez constater** : RFECV trouve un **nombre optimal de 6 variables**, les mêmes 6 variables de signal.

### Exercice 2.3 : sélection séquentielle

**Avant de coder.** `SequentialFeatureSelector(direction="forward")` ajoute les variables **une à une**. À chaque tour, il essaie d'ajouter chacune des variables restantes, mesure l'AUC en validation croisée (ici 3 plis) et garde la meilleure. On compare le résultat au RFE.

<details><summary>Correction</summary>

```python
sfs = SequentialFeatureSelector(LogisticRegression(max_iter=1000), n_features_to_select=6,   # on s'arrête à 6 variables
                                direction="forward", scoring="roc_auc", cv=3)                # on ajoute une variable à la fois, évaluée en 3 plis
sfs.fit(Xs_train[features_propres], y_train)                                        # apprentissage

retenues_sfs = Xs_train[features_propres].columns[sfs.get_support()].tolist()       # les 6 variables choisies
print("SFS forward :", retenues_sfs)
print("Communes avec RFE :", sorted(set(retenues_sfs) & set(retenues_rfe)))         # intersection des deux sélections
# Le SFS est plus coûteux : à chaque étape il entraîne un modèle par variable candidate et par pli.
# Il est adapté à un nombre de variables modéré.
```

</details>

**Ce que vous devez constater** : la sélection séquentielle retient **les mêmes 6 variables** que le RFE : les 6 sont communes aux deux méthodes.

# Module 3 : Méthodes embedded

## Avant de coder

**Le principe.** La sélection est **intégrée à l'apprentissage** : le modèle choisit lui-même ses variables pendant qu'il s'entraîne.

**La régression L1 (Lasso).** On entraîne une régression logistique avec une **pénalité** : le modèle « paie » chaque fois qu'il donne du poids à une variable. Résultat : les variables **peu utiles reçoivent un coefficient exactement nul**, donc sortent du modèle. Le paramètre `C` règle la sévérité : **`C` petit = pénalité forte = moins de variables**. Avec des variables standardisées, les coefficients sont **comparables** entre eux, et leur **signe** est lisible : un coefficient négatif sur les frais signifie que plus les frais sont élevés, moins la collecte est probable.

**L'importance d'une forêt aléatoire.** Une forêt est un ensemble d'arbres de décision (des suites de questions oui/non). L'importance d'une variable mesure à quel point elle a servi à bien découper les fonds. **Biais** : les arbres trouvent des coupures « utiles » même sur du bruit, surtout sur des variables continues : le bruit garde donc une importance non nulle.

**L'importance par permutation.** On prend le jeu de **test**, on **mélange au hasard** les valeurs d'une variable (on casse son lien avec la cible) et on regarde **de combien l'AUC baisse**. Si l'AUC chute, la variable comptait ; si elle ne bouge pas, la variable était inutile. Elle est calculée sur le **test** et est moins biaisée que l'importance de la forêt.

### Exercice 3.1 : régression logistique L1

**Avant de coder.** On entraîne la régression L1 (`penalty="l1"`, `solver="liblinear"`, `C=0.1`), on affiche les coefficients (triés par valeur absolue) et on compte les coefficients nuls. `SelectFromModel(modèle, prefit=True)` récupère automatiquement les variables dont le coefficient n'est pas nul.

<details><summary>Correction</summary>

```python
l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.1)             # régression avec pénalité L1 ; C petit = pénalité forte
l1.fit(Xs_train[features_propres], y_train)                                  # apprentissage

coefs = pd.Series(l1.coef_[0], index=features_propres).sort_values(key=np.abs, ascending=False)   # coefficients triés par importance (valeur absolue)
print(coefs.round(3))
print("Coefficients nuls :", int((coefs == 0).sum()), "sur", len(coefs))     # nombre de variables éliminées par le modèle

sel_l1 = SelectFromModel(l1, prefit=True)                                    # sélecteur : garde les variables à coefficient non nul
retenues_l1 = Xs_train[features_propres].columns[sel_l1.get_support()].tolist()   # liste des variables retenues
print("L1 :", retenues_l1)
# Variables standardisées : les coefficients sont comparables entre eux.
# Le signe est interprétable : frais négatif, ESG et performance positifs.
```

</details>

**Ce que vous devez constater** : **7 coefficients sur 15 sont nuls**. Les 6 variables de signal ont les plus gros coefficients, avec des signes cohérents : `esg_score` (+0,56), `frais_pct` (-0,54), `tracking_error_pct` (-0,52), `perf_3a_ann_pct` (+0,33), `volatilite_pct` (-0,32), `perf_1a_pct` (+0,30). Le modèle retient aussi deux variables de bruit (`bruit_2` et `bruit_4`, coefficients minuscules) : avec `C = 0,1`, le L1 est un peu trop permissif.

### Exercice 3.2 : importance d'une forêt aléatoire

**Avant de coder.** `RandomForestClassifier(n_estimators=200, min_samples_leaf=5)` construit 200 arbres ; `min_samples_leaf=5` interdit les feuilles de moins de 5 fonds (évite d'apprendre par cœur). Les arbres n'ont **pas besoin de standardisation**. `feature_importances_` donne l'importance de chaque variable (la somme vaut 1).

Les variables de bruit ont-elles une importance nulle ?

<details><summary>Correction</summary>

```python
rf = RandomForestClassifier(n_estimators=200, random_state=42, min_samples_leaf=5, n_jobs=-1)   # 200 arbres ; n_jobs=-1 : utilise tous les processeurs
rf.fit(X_train[features_propres], y_train)                # apprentissage sur les données brutes (les arbres n'ont pas besoin de standardisation)

imp_rf = pd.Series(rf.feature_importances_, index=features_propres).sort_values(ascending=False)   # importance de chaque variable
print(imp_rf.round(4))
imp_rf.plot(kind="barh", title="Importance (impureté) - forêt aléatoire").invert_yaxis()           # barres horizontales
plt.tight_layout()                                        # marges
plt.show()                                                # affiche
# Les variables de bruit gardent une importance non nulle : les arbres trouvent des coupures utiles par hasard,
# surtout sur les variables continues. L'importance d'impureté est donc biaisée.
```

</details>

**Ce que vous devez constater** : les 6 variables de signal ont les plus fortes importances (de 0,075 à 0,13), mais **les variables de bruit gardent une importance non nulle** (0,04 à 0,05, soit environ la moitié des variables de signal). C'est le biais de l'importance par impureté.

### Exercice 3.3 : importance par permutation

**Avant de coder.** `permutation_importance` mélange chaque variable du **test** 10 fois et mesure la baisse moyenne d'AUC (et son écart-type). Règle pratique : une variable dont l'importance moyenne est **inférieure à 2 fois son écart-type** n'est pas significative.

<details><summary>Correction</summary>

```python
perm = permutation_importance(rf, X_test[features_propres], y_test, n_repeats=10,        # 10 mélanges par variable
                              random_state=42, scoring="roc_auc", n_jobs=-1)             # mesure : baisse d'AUC
imp_perm = pd.DataFrame({"moyenne": perm.importances_mean, "ecart_type": perm.importances_std},
                        index=features_propres).sort_values("moyenne", ascending=False)  # tableau trié
print(imp_perm.round(4))

imp_perm["moyenne"].plot(kind="barh", xerr=imp_perm["ecart_type"],                       # barres avec barres d'erreur (écart-type)
                         title="Importance par permutation (test)").invert_yaxis()
plt.tight_layout()                                                                       # marges
plt.show()                                                                               # affiche
# Les variables de bruit ont une importance proche de 0 (parfois légèrement négative), contrairement à l'impureté.
# Règle simple : une variable dont la moyenne est inférieure à 2 écarts-types est considérée comme non significative.
```

</details>

**Ce que vous devez constater** : l'importance par permutation sépare mieux. Cinq variables de signal sont entre 0,045 et 0,066, alors que toutes les variables de bruit sont **proches de 0** (valeurs comprises entre -0,003 et +0,002, parfois négatives). `volatilite_pct` a une importance de 0,019 pour un écart-type de 0,010 : elle est à 1,8 écart-type, juste sous la règle des 2, ce qui montre qu'elle est la variable de signal la plus faible.

### Exercice 3.4 : sélection par importance (forêt)

**Avant de coder.** `SelectFromModel(forêt, threshold="median")` garde les variables dont l'importance dépasse **la médiane** : c'est-à-dire la moitié des variables les plus importantes.

<details><summary>Correction</summary>

```python
sel_rf = SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=42, min_samples_leaf=5, n_jobs=-1),
                         threshold="median")             # garde les variables au-dessus de la médiane des importances
sel_rf.fit(X_train[features_propres], y_train)           # entraîne la forêt puis calcule le seuil
retenues_rf = np.array(features_propres)[sel_rf.get_support()].tolist()   # liste des variables retenues
print("Forêt :", retenues_rf)
```

</details>

**Ce que vous devez constater** : la forêt garde les 6 variables de signal, plus **deux variables de bruit** (`bruit_2` et `bruit_3`), car garder « la moitié » des variables impose d'en retenir 8 sur 15.

# Module 4 : Pièges

## Piège 1 : la fuite de données (*data leakage*)

Une variable calculée **après** la cible (par exemple le flux réel du trimestre suivant) donne un score excellent en entraînement... mais **n'existe pas au moment de la prédiction**. Le modèle semble parfait et ne sert à rien. **Question à poser pour chaque variable** : « cette information est-elle disponible **à la date où la prédiction sera utilisée** ? ». Un score trop parfait doit alerter.

## Piège 2 : le biais de sélection

Sélectionner les variables sur **toutes** les données **avant** la validation croisée donne un score **optimiste** : la sélection a déjà « vu » les données de validation. Sur 500 variables de pur bruit, on trouvera toujours 10 variables qui semblent liées à la cible **par hasard** ; si on les choisit avant de valider, on mesure un score trop beau. La solution : placer la sélection **dans le `Pipeline`**, pour qu'elle soit refaite à l'intérieur de chaque pli.

### Exercice 4.1 : détecter une variable issue du futur

**Avant de coder.** On ajoute à `df` une colonne `flux_trimestre_suivant_meur`, qui est **positive quand la collecte est positive** et négative sinon (avec du bruit) : c'est le flux **réel** du trimestre qu'on cherche à prédire, donc une variable du futur. On calcule les scores F avec cette variable, puis l'AUC avec et sans elle.

1. Ajoutez la colonne.
2. Recalculez les scores F. Que constatez-vous ?
3. Comparez l'AUC avec et sans cette variable. Que décidez-vous ?

<details><summary>Correction</summary>

```python
df_fuite = df.copy()                                                                    # copie de travail
df_fuite["flux_trimestre_suivant_meur"] = np.where(y == 1, 1, -1) * np.abs(rng.normal(40, 20, n)) + rng.normal(0, 10, n)   # signe = la cible : variable du futur

Xf = df_fuite.loc[X_train.index, features_propres + ["flux_trimestre_suivant_meur"]]    # variables propres + la variable du futur
f, p = f_classif(StandardScaler().fit_transform(Xf), y_train)                           # scores F
print(pd.Series(f, index=Xf.columns).sort_values(ascending=False).head(3).round(1))     # la variable "du futur" écrase toutes les autres

def auc_cv(X, y):
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])   # standardisation + modèle
    return cross_val_score(pipe, X, y, cv=5, scoring="roc_auc").mean()                  # AUC moyen en validation croisée

print("AUC sans fuite :", round(auc_cv(X_train[features_propres], y_train), 3))
print("AUC avec fuite :", round(auc_cv(Xf, y_train), 3))
# Un score quasi parfait doit alerter. Question à poser pour chaque variable :
# "Cette information est-elle disponible à la date où la prédiction sera utilisée ?" Sinon, on l'exclut.
```

</details>

**Ce que vous devez constater** : le score F de la variable du futur est de **3 389**, contre 64 pour la meilleure variable légitime : elle écrase toutes les autres. L'AUC passe de **0,771 à 0,998** : un score quasi parfait qui doit déclencher l'alerte. Décision : **exclure** cette variable, car elle n'est pas connue au moment de la prédiction.

### Exercice 4.2 : biais de sélection sur du bruit pur

**Avant de coder.** On fabrique **100 fonds** décrits par **500 variables de pur bruit** et une cible **tirée au hasard** : aucune variable ne peut prédire la cible. Un modèle honnête doit donc obtenir environ **50 %** de bonnes réponses (le hasard, comme pile ou face). On compare :
- la **mauvaise méthode** : choisir les 10 meilleures variables sur **toutes** les données, puis valider ;
- la **bonne méthode** : choisir les variables **dans un `Pipeline`**, refait à chaque pli.

1. Appliquez les deux méthodes.
2. Comparez les deux scores. Que vaut-il théoriquement ?

<details><summary>Correction</summary>

```python
Xb = rng.normal(size=(100, 500))                       # 100 lignes, 500 colonnes de pur bruit
yb = rng.integers(0, 2, 100)                           # cible aléatoire : aucune variable n'est utile

# Erreur : la sélection a vu toutes les lignes, y compris celles des plis de validation
sel = SelectKBest(f_classif, k=10).fit(Xb, yb)         # choisit les 10 « meilleures » variables sur TOUTES les données
acc_biais = cross_val_score(LogisticRegression(max_iter=1000), sel.transform(Xb), yb, cv=5).mean()   # validation croisée APRÈS la sélection

# Correct : la sélection est refaite à l'intérieur de chaque pli
pipe = Pipeline([("sel", SelectKBest(f_classif, k=10)), ("clf", LogisticRegression(max_iter=1000))])  # la sélection fait partie du pipeline
acc_ok = cross_val_score(pipe, Xb, yb, cv=5).mean()     # elle est refaite sur les seules données d'entraînement de chaque pli

print(f"Sélection hors validation : {acc_biais:.3f}")
print(f"Sélection dans le pipeline : {acc_ok:.3f}   (valeur théorique : environ 0.5)")
# Sur du pur bruit, la première approche affiche un score nettement supérieur à 0,5 : illusion.
# Règle : tout ce qui apprend (sélection, imputation, standardisation) va dans le Pipeline.
```

</details>

**Ce que vous devez constater** : sur du pur bruit, la sélection faite avant la validation affiche **0,74** de bonnes réponses : une illusion. La sélection dans le pipeline donne **0,55**, proche du hasard (0,5), ce qui est la vraie réponse.

# Module 5 : Stabilité et consensus

## Avant de coder

**Une bonne sélection est stable.** Si on change légèrement les données, la liste des variables retenues ne doit pas changer. Deux outils pour le vérifier :

1. **Le bootstrap.** On tire au hasard, **avec remise**, un échantillon de la même taille que le train (certains fonds apparaissent plusieurs fois, d'autres pas du tout) : c'est un « échantillon légèrement différent ». On refait la sélection sur 50 de ces échantillons et on compte **la fréquence** avec laquelle chaque variable est retenue. Une vraie variable utile est retenue dans presque 100 % des cas ; une variable de bruit apparaît de façon capricieuse.
2. **Le consensus.** On croise **plusieurs méthodes** (filtre, wrapper, embedded) : une variable retenue par la plupart des méthodes est solide ; une variable retenue par une seule est suspecte.

### Exercice 5.1 : stabilité par bootstrap

**Avant de coder.** On répète 50 fois : tirage bootstrap (`rng.integers(0, taille, taille)` donne des numéros de lignes avec remise), régression L1, puis on **incrémente un compteur** pour chaque variable à coefficient non nul. On divise ensuite par 50 pour obtenir une fréquence.

<details><summary>Correction</summary>

```python
n_boot = 50                                                     # nombre de rééchantillonnages
compteur = pd.Series(0, index=features_propres, dtype=float)    # compteur de sélections par variable (démarre à 0)
Xp = Xs_train[features_propres].reset_index(drop=True)          # on repart d'une numérotation 0, 1, 2... pour pouvoir tirer des numéros de lignes
yp = y_train.reset_index(drop=True)

for b in range(n_boot):                                         # 50 tours
    idx = rng.integers(0, len(Xp), len(Xp))                     # tirage avec remise : numéros de lignes de l'échantillon bootstrap
    m = LogisticRegression(penalty="l1", solver="liblinear", C=0.1).fit(Xp.iloc[idx], yp.iloc[idx])   # régression L1 sur cet échantillon
    compteur += (m.coef_[0] != 0)                               # +1 pour chaque variable dont le coefficient n'est pas nul

frequences = (compteur / n_boot).sort_values(ascending=False)   # fréquence de sélection (de 0 à 1)
print(frequences.round(2))
frequences.plot(kind="barh", title="Fréquence de sélection (bootstrap)").invert_yaxis()   # barres horizontales
plt.axvline(0.8, color="red", linestyle="--")                   # ligne rouge : seuil de 80 %
plt.tight_layout()                                              # marges
plt.show()                                                      # affiche
# Les 6 variables de signal sont retenues dans 100 % des rééchantillonnages. Les variables de bruit apparaissent
# 30 à 80 % du temps : avec C=0.1, le L1 est trop permissif (bruit_2 dépasse même 0,8).
# Un seul seuil de fréquence ne suffit donc pas : on le croise avec d'autres méthodes (exercice suivant).
```

</details>

**Ce que vous devez constater** : les 6 variables de signal sont retenues dans **100 %** des rééchantillonnages. Les variables de bruit sont retenues entre 30 % et 82 % du temps (`bruit_2` : 0,82 ; `bruit_4` : 0,74 ; `bruit_5` : 0,62...). La stabilité bootstrap du L1 à `C = 0,1` ne suffit donc pas à écarter le bruit : d'où le consensus.

### Exercice 5.2 : tableau de consensus

**Avant de coder.** On construit un tableau : une ligne par variable, une colonne par méthode (1 = retenue, 0 = non), plus le **total** de méthodes qui retiennent la variable et sa **stabilité bootstrap**. On retient les variables choisies par **au moins 3 méthodes sur 5**.

<details><summary>Correction</summary>

```python
kbest = SelectKBest(f_classif, k=6).fit(Xs_train[features_propres], y_train)      # méthode 1 : les 6 meilleures selon le test F
retenues_kbest = np.array(features_propres)[kbest.get_support()].tolist()

methodes = {"KBest": retenues_kbest, "RFE": retenues_rfe, "SFS": retenues_sfs,   # les 5 listes de variables retenues
            "L1": retenues_l1, "Foret": retenues_rf}
consensus = pd.DataFrame({nom: [int(v in lst) for v in features_propres] for nom, lst in methodes.items()},
                         index=features_propres)                                   # 1 si la variable est dans la liste de la méthode
consensus["total"] = consensus.sum(axis=1)                                         # nombre de méthodes qui retiennent la variable
consensus["stabilite_boot"] = frequences.reindex(features_propres).round(2)        # fréquence de sélection bootstrap
consensus = consensus.sort_values(["total", "stabilite_boot"], ascending=False)    # tri par consensus puis par stabilité
print(consensus)

finales = consensus.index[consensus["total"] >= 3].tolist()                        # retenue par au moins 3 méthodes sur 5
print("Variables retenues par consensus :", finales)
# Le consensus réduit la dépendance à une méthode. Une variable retenue par une seule méthode est suspecte.
```

</details>

**Ce que vous devez constater** : les 6 variables de signal sont retenues par **les 5 méthodes** (total = 5). Les variables de bruit n'en convainquent que 2 au maximum (`bruit_2`) : un seuil de **3 méthodes sur 5** retient exactement les 6 variables de signal.

# Module 6 : Mini-projet, comparer des stratégies de sélection

## Avant de coder

**Contexte.** Le comité modèle demande de **justifier le jeu de variables** du modèle de prévision de collecte.

**La démarche.** On compare **6 stratégies**, chacune dans un `Pipeline` complet (standardisation, sélection, régression logistique), de la plus simple à la plus sophistiquée :

| Stratégie | Description |
|---|---|
| 1. toutes | les 20 variables, sans sélection |
| 2. propres | les variables restantes après suppression des constantes et doublons |
| 3. propres + KBest(6) | + les 6 meilleures selon le test F |
| 4. propres + RFE(6) | + élimination récursive à 6 variables |
| 5. propres + L1 | + régression L1 |
| 6. propres + forêt | + importance d'une forêt (médiane) |

Pour chacune, on mesure l'**AUC en validation croisée sur le train** (avec ses fluctuations), l'**AUC sur le test** et le **nombre de variables retenues**. On cherche la stratégie qui offre le **meilleur compromis** entre performance, simplicité et explicabilité.

**Livrables** : le tableau comparatif exporté (`selection_variables.csv`), la liste finale et 3 lignes de recommandation.

**Grille** : pipelines corrects, sans fuite /6, tableau comparatif /4, stabilité ou consensus /3, justification métier /4, lisibilité /3.

### Mini-projet

Réalisez la comparaison et la recommandation.

<details><summary>Correction</summary>

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)       # validation croisée à 5 plis
lr = lambda: LogisticRegression(max_iter=1000)                         # mini-fonction qui crée un modèle neuf à chaque appel

strategies = {                                                         # nom -> (colonnes utilisées, étape de sélection)
    "1_toutes": (features, [("sel", "passthrough")]),                  # passthrough : aucune sélection
    "2_propres": (features_propres, [("sel", "passthrough")]),
    "3_propres+KBest6": (features_propres, [("sel", SelectKBest(f_classif, k=6))]),
    "4_propres+RFE6": (features_propres, [("sel", RFE(lr(), n_features_to_select=6))]),
    "5_propres+L1": (features_propres, [("sel", SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1)))]),
    "6_propres+Foret": (features_propres, [("sel", SelectFromModel(
        RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1), threshold="median"))]),
}

lignes, retenues_par_strategie = [], {}
for nom, (cols, etapes) in strategies.items():                          # pour chaque stratégie
    pipe = Pipeline([("scale", StandardScaler())] + etapes + [("clf", lr())])    # standardisation + sélection + modèle
    auc_cv_train = cross_val_score(pipe, X_train[cols], y_train, cv=cv, scoring="roc_auc")   # AUC en validation croisée (sélection refaite dans chaque pli)
    pipe.fit(X_train[cols], y_train)                                    # entraînement final sur tout le train
    auc_test = roc_auc_score(y_test, pipe.predict_proba(X_test[cols])[:, 1])   # AUC sur le test
    sel = pipe.named_steps["sel"]                                       # l'étape de sélection
    masque = sel.get_support() if hasattr(sel, "get_support") else np.ones(len(cols), dtype=bool)   # variables retenues (toutes si passthrough)
    retenues_par_strategie[nom] = np.array(cols)[masque].tolist()       # liste des variables retenues
    lignes.append({"strategie": nom, "nb_variables": int(masque.sum()),
                   "auc_cv_moyen": auc_cv_train.mean(), "auc_cv_std": auc_cv_train.std(), "auc_test": auc_test})

tableau = pd.DataFrame(lignes).set_index("strategie").round(3)           # tableau comparatif
print(tableau)
tableau.to_csv("selection_variables.csv")                                # export

for nom in ["5_propres+L1", "6_propres+Foret"]:                          # variables retenues par L1 et par la forêt
    print(nom, "->", retenues_par_strategie[nom])

tableau["auc_cv_moyen"].plot(kind="bar", yerr=tableau["auc_cv_std"], title="AUC en validation croisée par stratégie")   # barres avec barres d'erreur
plt.ylim(0.5, 1)                                                         # axe vertical de 0,5 (hasard) à 1
plt.tight_layout()                                                       # marges
plt.show()                                                               # affiche
# Recommandation : les AUC sont quasiment identiques (0,77 à 0,78, écarts très inférieurs à l'écart-type de 0,03)
# mais le nombre de variables varie de 6 à 20. On retient la stratégie la plus parcimonieuse (KBest ou RFE à 6 variables),
# plus lisible pour un comité et moins sensible aux changements de données. Le L1 (C=0.1) et la forêt
# conservent 2 variables de bruit : réduire C ou fixer un seuil plus strict les écarterait.
# Vérifier que chaque variable retenue est disponible à la date de prédiction (pas de variable issue du futur)
# et cohérente avec la logique métier (frais, ESG, performance).
```

</details>

**Ce que vous devez constater**

| Stratégie | Variables | AUC validation croisée | Écart-type | AUC test |
|---|---|---|---|---|
| 1. toutes | 20 | 0,770 | 0,031 | 0,793 |
| 2. propres | 15 | 0,771 | 0,032 | 0,794 |
| 3. propres + KBest(6) | **6** | **0,777** | 0,031 | **0,798** |
| 4. propres + RFE(6) | **6** | **0,777** | 0,031 | **0,798** |
| 5. propres + L1 | 8 | 0,775 | 0,033 | 0,795 |
| 6. propres + forêt | 8 | 0,775 | 0,032 | 0,797 |

Les AUC sont **quasi identiques** (0,770 à 0,777, des écarts bien inférieurs à l'écart-type de 0,03), mais les stratégies à **6 variables** sont légèrement meilleures et trois fois plus simples que le jeu complet. L'L1 et la forêt conservent 2 variables de bruit. **Recommandation** : retenir les 6 variables de signal (KBest ou RFE), les plus lisibles pour un comité, les plus stables, et vérifier qu'elles sont toutes disponibles à la date de prédiction.

# Module 7 : QCM de validation

1. Pourquoi réduire le nombre de variables ? a) pour accélérer uniquement b) pour limiter le surapprentissage et améliorer la lisibilité c) pour augmenter la corrélation d) pour supprimer la cible
2. Quelle méthode appartient à la famille « filtre » ? a) RFE b) L1 c) `SelectKBest(f_classif)` d) importance des arbres
3. `VarianceThreshold` sur des données standardisées : a) est très efficace b) ne distingue plus les variables non constantes c) supprime les corrélées d) supprime la cible
4. Deux variables corrélées à 0,98 : a) on garde les deux b) on en garde une, la plus interprétable ou la moins coûteuse c) on supprime la cible d) on les multiplie
5. RFE : a) ajoute des variables une par une b) retire récursivement la variable la moins importante c) utilise uniquement la variance d) exclut la validation croisée
6. La régression L1 sélectionne en : a) ajoutant du bruit b) mettant à zéro certains coefficients c) triant les lignes d) supprimant les lignes
7. Pourquoi l'importance par permutation est-elle préférable à l'importance d'impureté ? a) elle est plus rapide b) elle est calculée sur le test et moins biaisée en faveur des variables continues c) elle ignore le modèle d) elle ne nécessite pas de données
8. Que faut-il faire de la sélection de variables dans une validation croisée ? a) la faire avant sur toutes les données b) la placer dans le `Pipeline` pour la refaire à chaque pli c) la faire sur le test d) l'ignorer
9. Une variable donne un AUC de 0,99 à elle seule. Premier réflexe : a) la garder b) chercher une fuite de données c) augmenter k d) la standardiser
10. La fréquence de sélection par bootstrap mesure : a) la performance b) la stabilité de la sélection c) la corrélation d) la variance
11. Un AUC de 0,5 signifie : a) un classement parfait b) un modèle qui ne fait pas mieux que le hasard c) un modèle sans variable d) une corrélation de 0,5
12. À performance égale entre un modèle à 6 variables et un modèle à 20 variables, on choisit : a) le modèle à 20 variables b) le modèle à 6 variables (parcimonie) c) le plus récent d) au hasard

<details><summary>Correction</summary>

**Corrigé** : 1-b, 2-c, 3-b, 4-b, 5-b, 6-b, 7-b, 8-b, 9-b, 10-b, 11-b, 12-b.

</details>

## Bonnes pratiques

- **Commencer par le nettoyage simple** : constantes, quasi constantes, doublons, identifiants.
- **Se méfier des scores trop parfaits** : chercher la fuite de données.
- **Placer la sélection dans le `Pipeline`** pour qu'elle soit refaite à chaque pli.
- **Préférer plusieurs méthodes** et un consensus à une méthode unique.
- **Mesurer la stabilité** (bootstrap) avant de figer la liste.
- **À performance proche, choisir le modèle le plus parcimonieux** et le plus explicable.
- **Documenter la justification métier** de chaque variable retenue ou exclue.

## Extensions possibles

- Importance SHAP pour expliquer les contributions individuelles.
- `ElasticNet` (L1 + L2) quand les variables sont corrélées.
- Sélection stable (*stability selection*) avec plusieurs valeurs de `C`.
- Réduction de dimension (ACP) comme alternative à la sélection.
- Suivi de la dérive des variables retenues en production.
