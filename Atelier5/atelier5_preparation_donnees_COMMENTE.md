# Atelier 5 : Préparation des données : valeurs manquantes et encodage des variables catégorielles (version expliquée et commentée)

**Public** : participants gérants d'actifs, analystes, data analysts (niveau débutant à intermédiaire en Python)
**Durée** : 1 journée (environ 6 h 30)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : Atelier 1 (pandas), Atelier 2 (moyenne, médiane, écart-type), Atelier 4 (outliers)

**Contexte fil rouge** : l'équipe data d'un gérant d'actifs européen prépare une base de **300 fonds** pour prédire si un fonds aura une **collecte nette positive** le trimestre suivant. Les données brutes contiennent des **valeurs manquantes** (vraies et déguisées) et des **variables catégorielles** (classe d'actifs, devise, domicile, note ESG, équipe de gestion) que les modèles ne savent pas lire telles quelles.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les choix d'imputation et d'encodage sont pédagogiques : en projet réel, ils se valident avec le métier et par la performance du modèle.

## Comment lire cet atelier

- **Avant chaque code** : un encadré « Avant de coder » explique l'idée avec des mots simples et un exemple de gestion d'actifs.
- **Dans chaque code** : chaque ligne importante est commentée (le texte après `#` dit ce que fait la ligne).
- **Après chaque code** : une rubrique « Ce que vous devez constater » donne la lecture du résultat.

## Pourquoi préparer les données ?

Un modèle d'IA est comme un tableur très exigeant : il ne comprend que des **nombres** et refuse les **cases vides**. Avant de l'entraîner, il faut donc :

1. **combler ou traiter les cases vides** (valeurs manquantes) ;
2. **transformer les mots en nombres** (« Actions », « EUR », « Luxembourg »...) : c'est l'**encodage** ;
3. faire tout cela **sans tricher** : sans que le modèle ne « voie » à l'avance les données qui serviront à le tester (la **fuite de données**).

## Objectifs pédagogiques

1. Diagnostiquer les valeurs manquantes : comptage, pourcentage, marqueurs déguisés (`"n.d."`, `-999`, `"NC"`).
2. Distinguer les mécanismes de manquement (aléatoire ou lié à une autre variable) et choisir un traitement.
3. Traiter les valeurs nulles : suppression (`dropna`), remplacement (`fillna`) par constante, moyenne, médiane, mode, médiane par groupe, indicateur de manquement.
4. Appliquer le **label encoding** (`LabelEncoder`, `factorize`, `OrdinalEncoder`) et l'encodage ordinal pour la note ESG.
5. Appliquer le **one-hot encoding** (`get_dummies`, `OneHotEncoder`) et éviter le piège de la colinéarité.
6. Appliquer le **frequency encoding** pour une variable à nombreuses modalités.
7. Éviter la fuite de données (*data leakage*) : ajuster les transformations sur l'échantillon d'entraînement uniquement.
8. Assembler le tout dans un `ColumnTransformer` / `Pipeline` reproductible.

## Glossaire : les mots à connaître

| Mot | Signification simple | Exemple en gestion d'actifs |
|---|---|---|
| **Valeur manquante** (`NaN`) | une case vide : l'information n'est pas disponible | frais non renseignés pour un fonds immobilier |
| **Marqueur déguisé** | une valeur qui **signifie** « pas de donnée » mais qui ressemble à une vraie valeur | `-999`, `"n.d."`, `"NC"` |
| **Imputation** | remplacer une valeur manquante par une valeur plausible | mettre la médiane des frais de la classe d'actifs |
| **Médiane / moyenne / mode** | la valeur du milieu / la moyenne / la valeur **la plus fréquente** (pour des catégories) | le domicile le plus fréquent : la France |
| **Variable catégorielle** | une variable qui prend ses valeurs dans une liste de catégories (des mots) | classe d'actifs, devise |
| **Nominale / ordinale** | catégories **sans ordre** (EUR, USD) / catégories **avec un ordre naturel** (note ESG de A à G) | |
| **Encodage** | transformer des catégories en nombres | « Actions » devient 0 |
| **Label encoding** | un entier par catégorie (0, 1, 2...) | note ESG : A = 1, B = 2... |
| **One-hot encoding** | une colonne 0/1 par catégorie | colonnes `devise_EUR`, `devise_USD`... |
| **Frequency encoding** | chaque catégorie est remplacée par sa **fréquence** dans les données | une équipe qui gère 8 % des fonds devient 0,08 |
| **Colinéarité** | une colonne se **déduit exactement** des autres, ce qui perturbe les modèles linéaires | si toutes les autres colonnes devise valent 0, la dernière vaut forcément 1 |
| **Cible** | la variable que le modèle doit prédire | `collecte_positive` (0 ou 1) |
| **Train / test** | les données **d'entraînement** (le modèle apprend dessus) / **de test** (on vérifie sur des données jamais vues) | 80 % / 20 % |
| **Fuite de données** (*data leakage*) | utiliser des informations du test pendant la préparation : les résultats sont alors **trop beaux pour être vrais** | calculer une médiane sur toutes les données avant de séparer train et test |
| **Standardisation** | ramener une variable à une moyenne de 0 et un écart-type de 1 : on exprime chaque valeur en « nombre d'écarts-types » (comme à l'atelier 2) | |
| **Pipeline** | une chaîne de transformations appliquées toujours dans le même ordre | imputer, encoder, standardiser, puis modéliser |

## Choisir le bon encodage

| Variable | Exemple | Type | Encodage conseillé |
|---|---|---|---|
| Nominale, peu de modalités | classe d'actifs, devise, domicile | sans ordre | one-hot |
| Ordinale | note ESG (A à G), SRI | ordre naturel | ordinal (ordre explicite) |
| Nominale, nombreuses modalités | équipe de gestion (24 équipes) | sans ordre | frequency encoding (ou target encoding avec validation croisée) |
| Cible binaire | collecte positive | oui/non | 0/1 |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et génération des données brutes | 20 min |
| 1 | Diagnostic des valeurs manquantes | 55 min |
| 2 | Traitement des valeurs nulles | 85 min |
| 3 | Label encoding et encodage ordinal | 50 min |
| 4 | One-hot encoding | 55 min |
| 5 | Frequency encoding | 45 min |
| 6 | Pipeline sans fuite de données | 55 min |
| 7 | Mini-projet : jeu de données prêt pour un modèle | 40 min |
| 8 | QCM et bilan | 15 min |

# Module 0 : Mise en place

## Avant de coder

**Que va-t-on fabriquer ?** Une base de **300 fonds** avec : des variables catégorielles (classe d'actifs, devise, domicile, style, catégorie de part, équipe de gestion, note ESG), des variables numériques (encours, ancienneté, volatilité, performance, frais, indicateur de risque SRI) et une **cible** `collecte_positive`.

**La cible** est tirée au hasard, mais de façon plus probable quand le fonds a une **bonne performance**, des **frais bas** et une **bonne note ESG** : c'est ce que le modèle devra retrouver.

**Les trous injectés** (de trois natures) :

| Nature | Exemple | Piège |
|---|---|---|
| **Vrais `NaN`** au hasard | performance manquante pour 6 % des fonds | facile à repérer |
| **Manquement lié à une autre variable** | frais manquants surtout pour l'**immobilier** | une imputation globale serait biaisée |
| **Marqueurs déguisés** | `-999` en volatilité, `"NC"` en domicile, `"n.d."` en note ESG | `isna()` **ne les voit pas** |

**Les bibliothèques nouvelles** : `scikit-learn` (`sklearn`) fournit les outils d'imputation, d'encodage, de pipeline et les modèles.

```python
import numpy as np                                   # NumPy : calcul numérique et tirages aléatoires
import pandas as pd                                  # pandas : tableaux de données
import matplotlib.pyplot as plt                      # matplotlib : graphiques
from sklearn.model_selection import train_test_split # sépare les données en train et test
from sklearn.impute import SimpleImputer, KNNImputer # outils d'imputation des valeurs manquantes
from sklearn.preprocessing import (LabelEncoder, OrdinalEncoder, OneHotEncoder, StandardScaler)   # outils d'encodage et de standardisation
from sklearn.compose import ColumnTransformer        # applique des transformations différentes selon les colonnes
from sklearn.pipeline import Pipeline                # enchaîne des étapes de transformation
from sklearn.base import BaseEstimator, TransformerMixin   # base pour écrire nos propres transformations
from sklearn.linear_model import LogisticRegression  # un modèle simple de classification (oui/non)

rng = np.random.default_rng(42)                      # graine : résultats reproductibles
```

```python
n = 300                                                                        # nombre de fonds
classes_liste = ["Actions", "Obligations", "Diversifié", "Monétaire", "Immobilier"]
params = {  # pour chaque classe : (performance moyenne %, volatilité %, frais %, SRI typique)
    "Actions": (8.0, 16.0, 1.40, 5), "Obligations": (3.0, 5.0, 0.80, 3),
    "Diversifié": (5.0, 9.0, 1.10, 4), "Monétaire": (2.5, 0.5, 0.20, 1),
    "Immobilier": (4.0, 7.0, 1.50, 4),
}
classe = rng.choice(classes_liste, n, p=[0.30, 0.25, 0.20, 0.15, 0.10])       # classe d'actifs de chaque fonds (probabilités différentes)
equipes = [f"Equipe_{i:02d}" for i in range(1, 31)]                            # 30 équipes de gestion : Equipe_01 à Equipe_30
p_equipe = rng.dirichlet(np.ones(30) * 0.5)                                    # poids aléatoires : certaines équipes gèrent beaucoup plus de fonds

df = pd.DataFrame({
    "isin": [f"FR{rng.integers(10**9, 10**10)}" for _ in range(n)],            # identifiant du fonds (ISIN fictif)
    "classe_actifs": classe,
    "devise": rng.choice(["EUR", "USD", "GBP", "JPY"], n, p=[0.70, 0.20, 0.06, 0.04]),
    "domicile": rng.choice(["France", "Luxembourg", "Irlande"], n, p=[0.50, 0.35, 0.15]),
    "style": rng.choice(["Actif", "Passif"], n, p=[0.6, 0.4]),
    "categorie_part": rng.choice(["Retail", "Institutionnel", "Salariale"], n, p=[0.5, 0.3, 0.2]),
    "equipe_gestion": rng.choice(equipes, n, p=p_equipe),
    "esg_note": rng.choice(list("ABCDEFG"), n, p=[0.05, 0.15, 0.25, 0.25, 0.15, 0.10, 0.05]),   # note ESG de A (meilleure) à G
    "encours_meur": np.round(rng.lognormal(6.3, 0.9, n), 1),                   # encours en M EUR (asymétrique)
    "anciennete_ans": rng.integers(1, 25, n).astype(float),                    # ancienneté en années (de 1 à 24)
})
df["volatilite_pct"] = [round(abs(rng.normal(params[c][1], params[c][1] * 0.15)), 2) for c in classe]   # volatilité selon la classe
df["perf_1a_pct"]    = [round(rng.normal(params[c][0], params[c][1] * 0.5), 2) for c in classe]         # performance à 1 an
df["frais_pct"]      = [round(max(0.05, rng.normal(params[c][2], 0.15)), 2) for c in classe]            # frais de gestion (au moins 0,05 %)
df["sri"]            = [int(np.clip(params[c][3] + rng.integers(-1, 2), 1, 7)) for c in classe]         # indicateur de risque de 1 à 7

# Cible : collecte nette positive (plus probable avec bonne perf, frais bas, bonne note ESG)
esg_rang = df["esg_note"].map({k: i for i, k in enumerate("ABCDEFG")})        # rang de la note : A = 0 ... G = 6
score = 0.20 * (df["perf_1a_pct"] - 4) - 0.8 * (df["frais_pct"] - 1) + 0.3 * (3 - esg_rang)   # « attractivité » du fonds
df["collecte_positive"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)   # plus le score est haut, plus la collecte positive est probable

# --- Injection des valeurs manquantes ---
def trouer(col, frac):
    df.loc[rng.random(n) < frac, col] = np.nan                                 # met NaN dans une fraction (frac) des lignes de la colonne

trouer("perf_1a_pct", 0.06)                                                    # 6 % de performances manquantes
trouer("encours_meur", 0.04)
trouer("anciennete_ans", 0.05)
trouer("frais_pct", 0.03)
df.loc[(df["classe_actifs"] == "Immobilier") & (rng.random(n) < 0.40), "frais_pct"] = np.nan   # manquement LIÉ à la classe : 40 % des fonds immobiliers
trouer("esg_note", 0.08)

# Marqueurs déguisés (pas de vrais NaN !)
df.loc[rng.random(n) < 0.04, "volatilite_pct"] = -999        # code « pas de donnée »
df.loc[rng.random(n) < 0.05, "domicile"] = "NC"              # « non communiqué »
df.loc[rng.random(n) < 0.03, "esg_note"] = "n.d."            # « non disponible »

df_brut = df.copy()                                          # sauvegarde des données brutes
df_brut.to_csv("fonds_bruts.csv", index=False)               # export CSV (index=False : sans les numéros de ligne)
print(df_brut.shape)
```

**Ce que vous devez constater** : la base contient **300 lignes et 15 colonnes**. Le fichier `fonds_bruts.csv` est créé : c'est lui que nous rechargeons au module 1.

# Module 1 : Diagnostic des valeurs manquantes

## Avant de coder

**Premier piège : les manquants déguisés.** `isna()` ne détecte que les vraies cases vides (`NaN`). Les marqueurs comme `-999`, `"n.d."` ou `"NC"` ressemblent à des données ordinaires : si on ne les convertit pas en `NaN`, ils sont traités comme de vraies valeurs. Exemple dramatique : une volatilité de **-999 %** dans une moyenne fausse tout.

**Deuxième question : pourquoi les données manquent-elles ?** Le traitement dépend de la cause :

| Mécanisme | Signification | Exemple | Conséquence |
|---|---|---|---|
| **Aléatoire** (MCAR) | le manquement n'a aucun lien avec les données | une VL non saisie par oubli | le plus simple à traiter |
| **Lié à une autre variable** (MAR) | le manquement dépend d'une autre colonne | les frais manquent surtout en **immobilier** | une imputation globale serait biaisée : il faut imputer **par groupe** |
| **Lié à la valeur elle-même** (MNAR) | la donnée manque **parce que** sa valeur est gênante | un fonds ne publie pas une performance très mauvaise | très difficile ; il faut en parler au métier |

### Exercice 1.1 : comptage naïf

**Avant de coder.** On recharge le fichier brut, on regarde sa structure avec `info()` (types et nombre de valeurs non nulles) et on compte les `NaN` avec `isna().sum()`. Puis on regarde de plus près trois colonnes qui semblent complètes.

1. Chargez `fonds_bruts.csv` dans `df`.
2. Affichez `info()` et le nombre de `NaN` par colonne avec `isna().sum()`.
3. Les colonnes `volatilite_pct`, `domicile` et `esg_note` vous semblent-elles complètes ? Vérifiez avec `describe()` et `value_counts()`.

<details><summary>Correction</summary>

```python
df = pd.read_csv("fonds_bruts.csv")                          # on recharge le fichier brut
df.info()                                                     # colonnes, types, nombre de valeurs non nulles
print(df.isna().sum())                                        # nombre de vrais NaN par colonne

print(df["volatilite_pct"].describe())                        # le minimum vaut -999 : valeur sentinelle
print(df["domicile"].value_counts())                          # « NC » apparaît comme une modalité à part entière
print(df["esg_note"].value_counts(dropna=False))              # « n.d. » en plus des NaN
# Les trois colonnes semblent complètes avec isna(), mais contiennent des manquants déguisés.
```

</details>

**Ce que vous devez constater** : `info()` indique 300 valeurs non nulles pour `volatilite_pct` et `domicile` : elles *semblent* complètes. En réalité, la volatilité a un minimum de **-999** (ce qui fausse la moyenne : -28 % !), `domicile` contient **19 fois « NC »**, et `esg_note` contient **8 fois « n.d. »** en plus de 31 `NaN`.

### Exercice 1.2 : convertir les marqueurs en vrais NaN

**Avant de coder.** `df.replace({ancienne_valeur: nouvelle_valeur})` remplace des valeurs dans tout le tableau. On remplace les trois marqueurs par `np.nan`, puis on recompte : le **nombre** de manquants par colonne et leur **pourcentage** (`df.isna().mean()` donne la proportion de manquants ; on la multiplie par 100).

Remplacez `"n.d."`, `"NC"` et `-999` par `np.nan`, puis calculez le nombre et le pourcentage de manquants par colonne.

<details><summary>Correction</summary>

```python
df = df.replace({"n.d.": np.nan, "NC": np.nan, -999: np.nan})     # les marqueurs deviennent de vrais NaN

manquants = pd.DataFrame({
    "nb_nan": df.isna().sum(),                                    # nombre de manquants par colonne
    "pourcentage": (df.isna().mean() * 100).round(1),             # pourcentage de manquants par colonne
})
print(manquants[manquants["nb_nan"] > 0].sort_values("nb_nan", ascending=False))   # on affiche les colonnes concernées, les plus touchées en premier
```

</details>

**Ce que vous devez constater** : après conversion, 7 colonnes ont des manquants : `esg_note` 39 (13 %), `perf_1a_pct` 23 (7,7 %), `domicile` 19 (6,3 %), `anciennete_ans` 16 (5,3 %), `frais_pct` 15 (5 %), `volatilite_pct` 11 (3,7 %) et `encours_meur` 10 (3,3 %). Les marqueurs déguisés pesaient donc lourd : 19 domiciles, 11 volatilités et 8 notes ESG n'étaient pas comptés.

### Exercice 1.3 : où manquent les données ?

**Avant de coder.** On cherche à comprendre **pourquoi** les données manquent, en trois étapes :
1. un graphique des pourcentages de manquants par colonne ;
2. le taux de frais manquants **par classe d'actifs** (si le manquement était aléatoire, il serait similaire partout) ;
3. la performance moyenne des fonds **avec** et **sans** frais renseignés (existe-t-il un lien ?).

<details><summary>Correction</summary>

```python
(df.isna().mean() * 100).sort_values(ascending=False).head(8).plot(kind="bar", title="% de valeurs manquantes")   # barres des 8 colonnes les plus touchées
plt.ylabel("%")                                                   # axe vertical
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche

print((df["frais_pct"].isna().groupby(df["classe_actifs"]).mean() * 100).round(1))   # taux de frais manquants par classe d'actifs
# L'immobilier concentre les frais manquants : le manquement dépend d'une autre variable
# (on parle de MAR, missing at random). Une imputation par la médiane globale serait biaisée.

print(df.groupby(df["frais_pct"].isna())["perf_1a_pct"].mean().round(2))   # performance moyenne selon que les frais sont manquants ou non
```

</details>

**Ce que vous devez constater** : **34,6 % des fonds immobiliers** n'ont pas de frais, contre 0 à 4 % pour les autres classes : le manquement n'est **pas aléatoire**, il dépend de la classe d'actifs. La performance moyenne est de 4,90 % quand les frais sont renseignés et 3,93 % quand ils manquent : écart modeste, calculé sur seulement 15 fonds, donc peu concluant.

# Module 2 : Traitement des valeurs nulles

## Avant de coder : quelle stratégie choisir ?

| Stratégie | Quand l'utiliser | Risque |
|---|---|---|
| **Supprimer les lignes** (`dropna`) | peu de manquants, hors cible | perte d'information, biais si le manquement n'est pas aléatoire |
| **Supprimer la colonne** | plus de 50 % de manquants et peu d'utilité | perte de variable |
| **Constante** (0, « Inconnu ») | le manquement a un sens métier | fausse les statistiques |
| **Moyenne** | variable symétrique, sans outlier | sensible aux outliers |
| **Médiane** | variable asymétrique ou avec outliers | réduit la variance |
| **Mode** | variable catégorielle | sur-représente la modalité dominante |
| **Médiane par groupe** | manquement lié à un groupe | nécessite un bon groupe |
| **Indicateur `_manquant`** | l'absence est informative | colonnes supplémentaires |
| **KNN / modèle** | corrélations fortes entre variables | coût, risque de fuite |

**Médiane ou moyenne ?** Comme à l'atelier 4 : la **médiane** est robuste aux valeurs extrêmes. Pour l'encours (très asymétrique, quelques fonds énormes), la médiane est le bon choix.

**KNN (K plus proches voisins)** : pour combler un trou, on regarde les **5 fonds les plus ressemblants** (volatilité, performance, SRI proches) et on prend la moyenne de leur valeur. C'est comme demander l'avis de 5 fonds « voisins ».

### Exercice 2.1 : suppression

**Avant de coder.** `dropna()` supprime les lignes comportant au moins un `NaN`. Deux variantes : `subset=[colonne]` (on ne regarde que cette colonne) et `thresh=k` (on garde les lignes ayant au moins k valeurs renseignées). Le tableau compte 15 colonnes.

1. Combien de lignes restent si on supprime toute ligne avec au moins un NaN ?
2. Combien si on ne supprime que les lignes où `perf_1a_pct` est manquant ?
3. Combien de lignes gardent au moins 14 valeurs renseignées (sur 15) ?
4. Quel inconvénient voyez-vous ?

<details><summary>Correction</summary>

```python
print("Avant :", len(df))                                                        # nombre de lignes initial
print("dropna() global :", len(df.dropna()))                                      # on supprime toute ligne avec au moins un NaN
print("dropna(subset=['perf_1a_pct']) :", len(df.dropna(subset=["perf_1a_pct"])))   # seulement si la performance manque
print("dropna(thresh=14) :", len(df.dropna(thresh=14)))                           # on garde les lignes ayant au moins 14 valeurs non nulles sur 15
# Inconvénient : la suppression globale élimine une grande part des fonds et biaise l'échantillon
# (notamment les fonds immobiliers, qui ont plus de frais manquants).
```

</details>

**Ce que vous devez constater** : supprimer toute ligne incomplète fait passer de **300 à 187 fonds**, soit **38 % de pertes**. Supprimer seulement les performances manquantes laisse 277 fonds ; exiger au moins 14 valeurs sur 15 en laisse 281. La suppression globale est donc trop coûteuse ici.

### Exercice 2.2 : remplacement par statistique

**Avant de coder.** `fillna(valeur)` remplace les `NaN` par une valeur. Sur une **copie** `d = df.copy()` (pour ne pas modifier `df`) :

1. `perf_1a_pct` : remplacer par la **moyenne** (variable à peu près symétrique).
2. `encours_meur` : remplacer par la **médiane** (variable asymétrique).
3. `domicile` et `esg_note` : remplacer par le **mode** (valeur la plus fréquente ; `mode()` renvoie une liste, on prend `[0]`).
4. `anciennete_ans` : remplacer par `0`. Cette valeur est-elle pertinente ?

<details><summary>Correction</summary>

```python
d = df.copy()                                                                    # copie de travail : df reste intact

d["perf_1a_pct"] = d["perf_1a_pct"].fillna(d["perf_1a_pct"].mean())             # moyenne
d["encours_meur"] = d["encours_meur"].fillna(d["encours_meur"].median())        # médiane : encours asymétrique
d["domicile"] = d["domicile"].fillna(d["domicile"].mode()[0])                   # mode : la modalité la plus fréquente
d["esg_note"] = d["esg_note"].fillna(d["esg_note"].mode()[0])                   # idem pour la note ESG
d["anciennete_ans"] = d["anciennete_ans"].fillna(0)                             # constante 0

print(d[["perf_1a_pct", "encours_meur", "anciennete_ans"]].isna().sum())        # plus aucun manquant
# 0 an d'ancienneté est trompeur : un fonds ne peut pas avoir 0 an ici (minimum 1).
# La médiane serait plus cohérente ; 0 ne convient que si le manquement signifie vraiment "aucune".
```

</details>

**Ce que vous devez constater** : plus aucun manquant dans les trois colonnes. Attention : remplacer par 0 une ancienneté qui vaut au minimum 1 an introduit une valeur impossible.

### Exercice 2.3 : médiane par classe d'actifs

**Avant de coder.** Les frais manquent surtout en immobilier, où ils sont plus élevés que la moyenne. Imputer par la médiane **globale** sous-estimerait ces frais. On impute par la médiane **de la classe d'actifs** : `groupby("classe_actifs")[col].transform("median")` renvoie, pour chaque ligne, la médiane **de sa classe** ; `fillna` l'utilise ensuite pour combler les trous.

Remplacez les `frais_pct` et `volatilite_pct` manquants par la médiane de leur classe et comparez avec la médiane globale pour l'immobilier.

<details><summary>Correction</summary>

```python
d = df.copy()                                                                    # copie de travail
for col in ["frais_pct", "volatilite_pct"]:                                      # on traite deux colonnes
    mediane_groupe = d.groupby("classe_actifs")[col].transform("median")         # médiane de la classe de chaque ligne
    d[col] = d[col].fillna(mediane_groupe)                                       # on comble les trous avec la médiane de classe

print(d[["frais_pct", "volatilite_pct"]].isna().sum())                           # plus aucun manquant
print("Médiane globale frais :", round(df["frais_pct"].median(), 2))
print("Médiane frais Immobilier :", round(df.loc[df["classe_actifs"] == "Immobilier", "frais_pct"].median(), 2))
# La médiane de groupe respecte la réalité de chaque classe (immobilier plus cher que monétaire),
# alors que la médiane globale sous-estimerait les frais de l'immobilier.
```

</details>

**Ce que vous devez constater** : la médiane globale des frais est de **1,11 %** alors que celle de l'immobilier est de **1,54 %** : imputer 1,11 % à un fonds immobilier sous-estimerait ses frais de 0,43 point. La médiane par classe évite ce biais.

### Exercice 2.4 : indicateur de manquement

**Avant de coder.** Parfois, **l'absence d'une information est elle-même une information** : un fonds sans note ESG est peut-être moins suivi. On crée donc, **avant** d'imputer, une colonne 0/1 qui mémorise où la donnée manquait. `.isna().astype(int)` transforme vrai/faux en 1/0.

Ajoutez `esg_manquant` et `frais_manquant`, puis regardez le taux de collecte positive selon `esg_manquant`.

<details><summary>Correction</summary>

```python
d = df.copy()                                                         # copie de travail
d["esg_manquant"] = d["esg_note"].isna().astype(int)                  # 1 si la note ESG manque, 0 sinon
d["frais_manquant"] = d["frais_pct"].isna().astype(int)               # idem pour les frais

print(d[["esg_manquant", "frais_manquant"]].mean().round(3))          # proportion de fonds concernés
print(d.groupby("esg_manquant")["collecte_positive"].mean().round(3)) # taux de collecte positive selon que la note ESG manque ou non
# L'absence d'information peut elle-même être un signal (ex. un fonds sans note ESG est peut-être
# moins suivi). L'indicateur permet au modèle de l'exploiter après imputation de la valeur.
```

</details>

**Ce que vous devez constater** : 13 % des fonds n'ont pas de note ESG et 5 % pas de frais. Le taux de collecte positive est de **56 %** quand la note ESG est renseignée et de **44 %** quand elle manque : l'absence pourrait être un signal (à prendre avec prudence, l'écart repose sur 39 fonds seulement).

### Exercice 2.5 : imputation avec scikit-learn

**Avant de coder.** scikit-learn propose des **imputeurs** réutilisables. Le principe : `fit` **apprend** (calcule la médiane de chaque colonne), `transform` **applique**. `fit_transform` fait les deux d'un coup.

1. `SimpleImputer(strategy="median")` sur les colonnes numériques.
2. `KNNImputer(n_neighbors=5)` sur `perf_1a_pct`, `volatilite_pct`, `frais_pct`, `sri`.
3. Comparez les valeurs imputées pour les 5 premiers fonds ayant des frais manquants.

<details><summary>Correction</summary>

```python
cols_num = ["encours_meur", "anciennete_ans", "volatilite_pct", "perf_1a_pct", "frais_pct", "sri"]   # colonnes numériques

imp_med = SimpleImputer(strategy="median")                                      # imputeur par la médiane
X_med = pd.DataFrame(imp_med.fit_transform(df[cols_num]), columns=cols_num, index=df.index)   # apprend les médianes puis comble les trous ; on remet en tableau pandas

cols_knn = ["perf_1a_pct", "volatilite_pct", "frais_pct", "sri"]               # colonnes pour le KNN
imp_knn = KNNImputer(n_neighbors=5)                                            # moyenne des 5 fonds les plus proches
X_knn = pd.DataFrame(imp_knn.fit_transform(df[cols_knn]), columns=cols_knn, index=df.index)

manquants_frais = df.index[df["frais_pct"].isna()][:5]                         # les 5 premiers fonds aux frais manquants
print(pd.DataFrame({"classe": df.loc[manquants_frais, "classe_actifs"],
                    "médiane": X_med.loc[manquants_frais, "frais_pct"],
                    "KNN": X_knn.loc[manquants_frais, "frais_pct"].round(2)}))
# KNN utilise la proximité de volatilité, de SRI et de performance : il retrouve mieux le niveau de frais
# propre à la classe d'actifs. Attention : les variables devraient être mises à l'échelle avant un KNN.
```

</details>

**Ce que vous devez constater** : la médiane impute **1,11 %** à tous les fonds. Le KNN est plus fin : il donne **0,21 %** pour le fonds monétaire (cohérent : les frais d'un monétaire sont très bas) et 1,09 à 1,39 % pour les fonds immobiliers et actions.

# Module 3 : Label encoding et encodage ordinal

## Avant de coder

**Pourquoi encoder ?** Les modèles calculent avec des nombres. « Actions », « Obligations » : ils ne savent pas quoi en faire. L'idée la plus simple est le **label encoding** : un entier par catégorie (0, 1, 2...).

**Le danger.** Un entier **crée un ordre**. Si « Actions » = 0, « Diversifié » = 1 et « Obligations » = 2, un modèle linéaire pensera qu'Obligations est « plus grand » qu'Actions, voire que Diversifié est « entre » les deux. Pour une **variable nominale** (sans ordre naturel) avec un modèle linéaire, c'est faux : on préfère le **one-hot** (module 4). Pour des **modèles à arbres**, ce n'est pas gênant.

**Quand le label encoding est idéal : les variables ordinales.** Une note ESG de A à G a un **ordre naturel** : A (meilleure) < B < C... On encode alors **en imposant l'ordre**, sinon l'encodeur trie par ordre alphabétique, ce qui fonctionne pour A à G mais pas pour « Faible », « Moyen », « Élevé » (l'ordre alphabétique serait Élevé, Faible, Moyen).

### Exercice 3.1 : `LabelEncoder` et `factorize`

**Avant de coder.** Deux outils : `LabelEncoder` (scikit-learn, ordre **alphabétique**) et `pd.factorize` (pandas, ordre **d'apparition**). `le.classes_` donne la correspondance. Que se passe-t-il pour un `NaN` ?

1. Encodez `classe_actifs` avec `LabelEncoder` et affichez la correspondance.
2. Faites de même avec `pd.factorize`.
3. Testez un `NaN`.

<details><summary>Correction</summary>

```python
le = LabelEncoder()                                                  # crée l'encodeur
df["classe_label"] = le.fit_transform(df["classe_actifs"])           # apprend les catégories et les remplace par des entiers (ordre alphabétique)
print(dict(zip(le.classes_, range(len(le.classes_)))))               # correspondance catégorie -> entier

codes, uniques = pd.factorize(df["classe_actifs"])                   # entiers par ordre d'apparition dans les données
print(list(uniques))                                                 # l'ordre des catégories rencontrées

print(pd.factorize(pd.Series(["A", np.nan, "B"]))[0])                # NaN devient -1 avec factorize
# LabelEncoder n'accepte pas les NaN : il faut imputer avant.
# Rappel : l'ordre alphabétique (Actions=0, Diversifié=1...) n'a aucune signification financière.
```

</details>

**Ce que vous devez constater** : `LabelEncoder` numérote par ordre **alphabétique** (Actions = 0, Diversifié = 1, Immobilier = 2, Monétaire = 3, Obligations = 4) ; `factorize` numérote par ordre d'**apparition** (Monétaire en premier). Le `NaN` devient -1 avec `factorize`.

### Exercice 3.2 : encodage ordinal de la note ESG

**Avant de coder.** La note ESG va de A (meilleure) à G (moins bonne). Deux méthodes pour imposer l'ordre :
- un **dictionnaire** avec `map` : `{"A": 1, "B": 2, ...}` ; un `NaN` reste `NaN` ;
- `OrdinalEncoder(categories=[liste ordonnée])`, qui n'accepte pas les `NaN` (on l'applique aux valeurs renseignées).

1. Encodez avec le dictionnaire (A = 1 ... G = 7). Que devient un NaN ?
2. Faites de même avec `OrdinalEncoder`.
3. Pourquoi imposer l'ordre est-il essentiel ?

<details><summary>Correction</summary>

```python
ordre = list("ABCDEFG")                                                          # ['A', 'B', ..., 'G'] : l'ordre explicite

# 1) dictionnaire : le NaN reste NaN (et sera imputé ensuite)
df["esg_ord"] = df["esg_note"].map({lettre: i + 1 for i, lettre in enumerate(ordre)})   # A -> 1, B -> 2, ... G -> 7
print(df["esg_ord"].value_counts(dropna=False).sort_index())                     # répartition, y compris les NaN

# 2) OrdinalEncoder avec ordre explicite
oe = OrdinalEncoder(categories=[ordre])                                          # on donne la liste ordonnée des catégories
valides = df[["esg_note"]].dropna()                                              # on ne garde que les notes renseignées
df.loc[valides.index, "esg_ord2"] = oe.fit_transform(valides)[:, 0] + 1          # encode (0 à 6) puis +1 pour partir de 1
print((df["esg_ord"].dropna() == df["esg_ord2"].dropna()).all())                 # les deux méthodes donnent le même résultat ?

# 3) Sans ordre explicite, OrdinalEncoder suit l'ordre alphabétique : ici il coïnciderait avec A..G,
# mais pour des libellés comme "Faible", "Moyen", "Élevé" l'ordre alphabétique serait faux.
```

</details>

**Ce que vous devez constater** : A = 1, B = 2... G = 7, et les 39 notes manquantes restent `NaN` (à imputer ensuite). Les deux méthodes donnent exactement le même résultat (`True`).

### Exercice 3.3 : une variable déjà ordinale, le SRI

**Avant de coder.** Le SRI (indicateur de risque de 1 à 7) est **déjà un entier ordonné** : il suffit de le contrôler (`between(1, 7)`) et de le garder tel quel.

Vérifiez qu'il n'y a pas de valeur hors de 1 à 7. Pourquoi ne pas le one-hot encoder ?

<details><summary>Correction</summary>

```python
print(sorted(df["sri"].unique()))                       # valeurs distinctes du SRI : contrôle de cohérence
assert df["sri"].between(1, 7).all()                    # assert : arrête le programme avec une erreur si une valeur sort de 1 à 7
# SRI est déjà un entier ordonné : il porte une information de rang (risque croissant).
# Le one-hot ferait perdre cet ordre et multiplierait les colonnes pour rien.
```

</details>

**Ce que vous devez constater** : le SRI prend les valeurs de 1 à 6 (aucune valeur hors de 1 à 7). Il est conservé tel quel.

# Module 4 : One-hot encoding

## Avant de coder

**Le principe.** Pour une variable nominale, on crée **une colonne par catégorie**, qui vaut 1 si le fonds appartient à cette catégorie, 0 sinon. Exemple pour la devise :

| devise | devise_EUR | devise_USD | devise_GBP | devise_JPY |
|---|---|---|---|---|
| EUR | 1 | 0 | 0 | 0 |
| USD | 0 | 1 | 0 | 0 |
| GBP | 0 | 0 | 1 | 0 |

Aucun ordre n'est imposé : chaque catégorie est indépendante.

**La colinéarité.** La somme des colonnes vaut toujours 1 : si on connaît toutes les colonnes sauf une, on **devine** la dernière. Pour un modèle linéaire, cette redondance parfaite est un problème. On supprime donc **une colonne** (`drop_first=True`) : une ligne de zéros signifie alors « la catégorie supprimée ».

**Le piège des nombreuses modalités.** Un one-hot sur une variable à 30 catégories crée 30 colonnes, la plupart du temps à 0 : ce sont des colonnes creuses, coûteuses et peu informatives. Sur un **identifiant** (ISIN), on crée autant de colonnes que de lignes : c'est absurde.

### Exercice 4.1 : `pd.get_dummies`

**Avant de coder.** `pd.get_dummies(colonne, prefix="classe", dtype=int)` crée les colonnes 0/1 (le préfixe donne des noms lisibles : `classe_Actions`). On vérifie que la somme des colonnes de chaque ligne vaut 1, puis on refait avec `drop_first=True`.

1. Appliquez `get_dummies` à `classe_actifs`.
2. Refaites-le avec `drop_first=True`.
3. Que signifie une ligne avec toutes les colonnes à 0 ?

<details><summary>Correction</summary>

```python
dummies = pd.get_dummies(df["classe_actifs"], prefix="classe", dtype=int)       # une colonne 0/1 par classe d'actifs
print(dummies.head())                                                           # aperçu
print(dummies.sum(axis=1).unique())                                             # somme de chaque ligne : 1 partout (une seule modalité active)

dummies_df = pd.get_dummies(df["classe_actifs"], prefix="classe", drop_first=True, dtype=int)   # on supprime la première colonne
print(dummies_df.columns.tolist())                                              # les colonnes restantes
# Avec drop_first, une ligne de zéros correspond à la modalité supprimée (ici "Actions", première par ordre alphabétique).
```

</details>

**Ce que vous devez constater** : 5 colonnes (une par classe d'actifs), dont la somme vaut toujours 1. Avec `drop_first=True`, la colonne `classe_Actions` disparaît : une ligne avec quatre zéros est un fonds **Actions**.

### Exercice 4.2 : plusieurs colonnes et valeurs manquantes

**Avant de coder.** On peut encoder plusieurs colonnes d'un coup. L'option `dummy_na=True` ajoute une colonne « manquant » (`_nan`) pour chaque variable. Elle est utile si le manquement est informatif.

Appliquez `get_dummies` à `devise`, `domicile`, `style` et `categorie_part` avec `dummy_na=True`. Combien de colonnes obtenez-vous ?

<details><summary>Correction</summary>

```python
cols_nominales = ["devise", "domicile", "style", "categorie_part"]                   # les variables nominales à encoder
dum = pd.get_dummies(df[cols_nominales], dummy_na=True, dtype=int)                   # une colonne par modalité, plus une colonne _nan par variable
print(dum.shape)                                                                     # dimensions du résultat
print(dum.columns.tolist())                                                          # noms des colonnes
# dummy_na=True crée une colonne par variable, même sans manquants (colonne de zéros inutile).
# Une alternative plus propre : imputer par "Inconnu" ou par le mode avant l'encodage.
```

</details>

**Ce que vous devez constater** : **16 colonnes**, dont 4 colonnes `_nan` (une par variable). Seule `domicile_nan` contient des 1 (19 fonds) : les 3 autres sont des colonnes de zéros inutiles.

### Exercice 4.3 : `OneHotEncoder` de scikit-learn

**Avant de coder.** `OneHotEncoder` fait la même chose que `get_dummies`, mais il **mémorise** les catégories apprises (`fit`) et les applique à de **nouvelles données** (`transform`) avec exactement les mêmes colonnes. Options : `handle_unknown="ignore"` (une catégorie jamais vue donne des zéros au lieu d'une erreur), `drop="first"` (évite la colinéarité), `sparse_output=False` (résultat en tableau normal).

1. Ajustez l'encodeur sur `domicile` (après imputation par le mode).
2. Transformez un nouveau fonds domicilié en « Suisse » (inconnu). Que se passe-t-il ?
3. Quel avantage face à `get_dummies` ?

<details><summary>Correction</summary>

```python
domicile_imp = df[["domicile"]].fillna(df["domicile"].mode()[0])                    # on remplace d'abord les NaN par le mode

ohe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)     # encodeur : ignore l'inconnu, supprime la 1re colonne
ohe.fit(domicile_imp)                                                               # apprend les modalités
print(ohe.get_feature_names_out())                                                  # noms des colonnes créées

print(ohe.transform(pd.DataFrame({"domicile": ["Suisse"]})))                        # modalité inconnue : toutes les colonnes à 0
# Avantage : l'encodeur mémorise les colonnes apprises et s'applique de façon identique à de nouvelles données
# (test, production). get_dummies recalcule les colonnes sur chaque jeu et peut les désaligner.
```

</details>

**Ce que vous devez constater** : l'encodeur crée 2 colonnes (`domicile_Irlande`, `domicile_Luxembourg`) car la France est supprimée. Pour la « Suisse », il renvoie `[0, 0]` sans erreur. **Attention** : c'est identique à la ligne d'un fonds domicilié en France. L'encodeur ne plante pas, mais confond l'inconnu avec la modalité supprimée.

### Exercice 4.4 : explosion de dimension

**Avant de coder.** Comptons le nombre de colonnes créées par un one-hot sur `equipe_gestion` (24 équipes) et sur `isin` (un identifiant unique par fonds).

<details><summary>Correction</summary>

```python
print(pd.get_dummies(df["equipe_gestion"]).shape[1], "colonnes pour equipe_gestion")   # une colonne par équipe
print(pd.get_dummies(df["isin"]).shape[1], "colonnes pour isin")                       # une colonne par fonds !
# Un identifiant (isin) ne doit JAMAIS être encodé : 300 colonnes pour 300 lignes, aucune généralisation possible.
# Avec 24 équipes, on obtient autant de colonnes creuses : pour une variable à nombreuses modalités,
# on utilise plutôt le frequency encoding (module suivant).
```

</details>

**Ce que vous devez constater** : **24 colonnes** pour les équipes (24 équipes présentes dans les données) et **300 colonnes** pour l'ISIN : autant de colonnes que de fonds, ce qui est absurde.

# Module 5 : Frequency encoding

## Avant de coder

**Le principe.** Chaque catégorie est remplacée par **sa fréquence** dans les données : la proportion de fonds de cette catégorie. Une équipe qui gère 12 fonds sur 300 devient 12/300 = **0,04**. On obtient **une seule colonne**, quel que soit le nombre de catégories : c'est la solution aux variables à nombreuses modalités.

**Ses limites.**
- **Collisions** : deux équipes différentes ayant la **même fréquence** reçoivent la **même valeur** : le modèle ne peut plus les distinguer.
- Le code mesure la « **popularité** » de la catégorie, pas son identité : cela n'a de sens que si la taille est liée à la cible.
- Une catégorie **inconnue** (absente du train) est encodée à **0**.
- Les fréquences doivent être calculées **sur le train uniquement** (voir le module 6).

### Exercice 5.1 : frequency encoding de l'équipe de gestion

**Avant de coder.** `value_counts(normalize=True)` donne la proportion de chaque équipe. `map` remplace ensuite chaque équipe de la colonne par sa proportion.

1. Calculez la fréquence de chaque équipe.
2. Créez `equipe_freq` avec `map`.
3. Vérifiez que la somme des fréquences vaut 1 et affichez les 5 équipes les plus fréquentes.

<details><summary>Correction</summary>

```python
freq = df["equipe_gestion"].value_counts(normalize=True)       # proportion de fonds par équipe
df["equipe_freq"] = df["equipe_gestion"].map(freq)             # chaque équipe est remplacée par sa proportion

print(round(freq.sum(), 6))                                    # 1.0 : les proportions couvrent tous les fonds
print(freq.head(5).round(3))                                   # les 5 équipes les plus fréquentes
print(df[["equipe_gestion", "equipe_freq"]].head())            # aperçu du résultat
```

</details>

**Ce que vous devez constater** : la somme des fréquences vaut 1. Les équipes les plus fréquentes sont `Equipe_23` (13,3 % des fonds), `Equipe_10` (13 %) et `Equipe_12` (9 %).

### Exercice 5.2 : collisions et interprétation

**Avant de coder.** On regarde combien de fréquences **distinctes** existent (`nunique`) et quelles équipes **partagent la même fréquence** (`duplicated(keep=False)` marque toutes les valeurs en double). Puis on découpe les fréquences en 3 tranches (`pd.qcut`) pour voir si le taux de collecte positive varie avec la « taille » de l'équipe.

<details><summary>Correction</summary>

```python
print(freq.nunique(), "fréquences distinctes pour", len(freq), "équipes")     # moins de fréquences que d'équipes : il y a des collisions

doublons = freq[freq.duplicated(keep=False)].sort_values()                    # équipes partageant exactement la même fréquence
print(doublons)                                                               # équipes indistinguables après encodage

tranches = pd.qcut(df["equipe_freq"], 3, labels=["Rare", "Moyenne", "Fréquente"], duplicates="drop")   # 3 tranches de taille égale
print(df.groupby(tranches, observed=True)["collecte_positive"].mean().round(3))   # taux de collecte positive par tranche
# Le frequency encoding perd l'identité de l'équipe : deux équipes de même taille sont confondues.
# Il mesure la "taille" ou la "popularité" de la modalité, utile si cela a un lien avec la cible.
```

</details>

**Ce que vous devez constater** : **17 fréquences distinctes pour 24 équipes** : 11 équipes partagent leur fréquence avec une autre (par exemple 3 équipes ne gèrent qu'un seul fonds) et deviennent indiscernables. Le taux de collecte positive est de 57 % pour les équipes rares contre 53 % pour les autres : le lien est faible.

### Exercice 5.3 : sans fuite de données

**Avant de coder.** **La règle d'or** : tout ce que l'on « apprend » à partir des données (une fréquence, une médiane...) doit être calculé **sur le train uniquement**, puis appliqué au test. Si on calcule les fréquences sur toutes les données, le pré-traitement « voit » déjà le test : c'est une **fuite de données**, et le score mesuré sera trop optimiste. Une équipe présente dans le test mais pas dans le train est encodée à 0 (`fillna(0)`).

1. Séparez train et test (80/20, `random_state=42`).
2. Calculez les fréquences sur le train uniquement.
3. Appliquez-les au train et au test.

<details><summary>Correction</summary>

```python
train, test = train_test_split(df, test_size=0.2, random_state=42)           # 80 % train, 20 % test ; la graine rend la séparation reproductible

freq_train = train["equipe_gestion"].value_counts(normalize=True)             # fréquences apprises sur le train seulement
train = train.assign(equipe_freq=train["equipe_gestion"].map(freq_train))     # encodage du train
test = test.assign(equipe_freq=test["equipe_gestion"].map(freq_train).fillna(0))   # encodage du test avec les fréquences du TRAIN ; équipe inconnue : 0

print("Équipes du test absentes du train :", set(test["equipe_gestion"]) - set(train["equipe_gestion"]))
print(test["equipe_freq"].isna().sum(), "NaN restants")
# Calculer les fréquences sur toutes les données ferait "voir" le test au pré-traitement : c'est une fuite.
```

</details>

**Ce que vous devez constater** : `Equipe_04` (un seul fonds) est dans le test mais pas dans le train : elle est encodée **0**, et aucun `NaN` ne reste.

# Module 6 : Pipeline sans fuite de données

## Avant de coder

**L'analogie de l'examen.** Si un participant révise avec le corrigé de l'examen, son résultat ne mesure plus ses vraies capacités. De même, si le pré-traitement « voit » le jeu de test, la performance mesurée est **trop belle pour être vraie**. Règle : toute transformation qui **apprend** quelque chose (médiane, catégories, fréquences, moyenne et écart-type) est ajustée (`fit`) sur le **train**, puis appliquée (`transform`) au **test**.

**Les outils qui automatisent cela.**

| Outil | Rôle | Analogie |
|---|---|---|
| `Pipeline` | enchaîne des étapes pour **une** colonne ou un groupe de colonnes (imputer, puis standardiser) | une chaîne de montage |
| `ColumnTransformer` | applique des **traitements différents selon les colonnes** (numériques, ESG, nominales...) et regroupe le tout | plusieurs chaînes de montage en parallèle |
| `fit` / `transform` | `fit` apprend sur le train, `transform` applique | on apprend la recette, puis on cuisine |

**Le standardisateur** (`StandardScaler`) ramène chaque variable numérique à une moyenne de 0 et un écart-type de 1 : on exprime chaque valeur en **nombre d'écarts-types** par rapport à la moyenne (comme le z-score de l'atelier 2).

**Un encodeur maison.** scikit-learn ne propose pas le frequency encoding en standard. On écrit donc notre propre classe `FrequencyEncoder` : une classe est un « moule » qui regroupe des fonctions. Elle doit avoir `fit` (apprend les fréquences), `transform` (les applique) et `get_feature_names_out` (donne les noms de colonnes).

```python
class FrequencyEncoder(BaseEstimator, TransformerMixin):          # notre encodeur compatible avec scikit-learn
    """Remplace chaque modalité par sa fréquence dans les données d'entraînement."""

    def fit(self, X, y=None):                                     # étape d'apprentissage (sur le train)
        X = pd.DataFrame(X)                                       # on s'assure d'avoir un tableau pandas
        self.colonnes_ = list(X.columns)                          # on mémorise les noms de colonnes
        self.freqs_ = {c: X[c].value_counts(normalize=True) for c in self.colonnes_}   # fréquences apprises, colonne par colonne
        return self                                               # scikit-learn attend que fit renvoie l'objet lui-même

    def transform(self, X):                                       # étape d'application (train ou test)
        X = pd.DataFrame(X, columns=self.colonnes_)               # tableau avec les mêmes colonnes
        sortie = pd.DataFrame({c: X[c].map(self.freqs_[c]).fillna(0) for c in self.colonnes_})   # remplace par la fréquence ; inconnu -> 0
        return sortie.to_numpy(dtype=float)                       # on renvoie un tableau de nombres

    def get_feature_names_out(self, input_features=None):         # noms des colonnes produites
        return np.array([f"{c}_freq" for c in self.colonnes_])
```

### Exercice 6.1 : assembler le `ColumnTransformer`

**Avant de coder.** On construit un pré-traitement qui applique, selon le type de colonne :

| Bloc | Colonnes | Traitement |
|---|---|---|
| numériques | encours, ancienneté, volatilité, performance, frais, SRI | imputation par la médiane (avec indicateur de manquement), puis standardisation |
| ESG | note ESG | imputation par le mode, puis encodage ordinal A à G |
| nominales | classe, devise, domicile, style, catégorie de part | imputation par le mode, puis one-hot |
| équipe | équipe de gestion | frequency encoding |

Puis on **sépare train et test** (80/20, **stratifié** sur la cible : les deux jeux gardent la même proportion de collectes positives), on **ajuste sur le train** (`fit_transform`) et on **transforme seulement** le test (`transform`).

<details><summary>Correction</summary>

```python
cible = "collecte_positive"                                                        # la variable à prédire
num = ["encours_meur", "anciennete_ans", "volatilite_pct", "perf_1a_pct", "frais_pct", "sri"]   # colonnes numériques
esg = ["esg_note"]                                                                 # note ESG (ordinale)
nom = ["classe_actifs", "devise", "domicile", "style", "categorie_part"]           # variables nominales
freq_cols = ["equipe_gestion"]                                                     # variable à nombreuses modalités

X = df[num + esg + nom + freq_cols]                                                # variables explicatives
y = df[cible]                                                                      # cible
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)   # 80/20, stratifié

pre_num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), # médiane + colonne indicatrice des manquants
                    ("scale", StandardScaler())])                                  # puis standardisation
pre_esg = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),              # mode
                    ("ord", OrdinalEncoder(categories=[list("ABCDEFG")]))])        # puis encodage ordinal avec l'ordre explicite
pre_nom = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),              # mode
                    ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))])   # puis one-hot

preprocess = ColumnTransformer([                                                   # un traitement par bloc de colonnes
    ("num", pre_num, num),
    ("esg", pre_esg, esg),
    ("nom", pre_nom, nom),
    ("freq", FrequencyEncoder(), freq_cols),
])

Xt_train = preprocess.fit_transform(X_train, y_train)     # apprend sur le train ET le transforme
Xt_test = preprocess.transform(X_test)                    # le test est seulement transformé
print(Xt_train.shape, Xt_test.shape)                      # dimensions (lignes, colonnes)
print(np.isnan(Xt_train).sum(), np.isnan(Xt_test).sum())  # nombre de NaN restants : 0
```

</details>

**Ce que vous devez constater** : le train compte 240 fonds et le test 60, tous deux avec **25 colonnes** et **aucun `NaN`**. Les médianes, catégories et fréquences ont été apprises sur les 240 fonds du train uniquement.

### Exercice 6.2 : inspecter les colonnes produites

**Avant de coder.** Le résultat est un tableau de nombres sans noms. `get_feature_names_out()` redonne les noms : leur préfixe indique le bloc d'origine (`num__`, `esg__`, `nom__`, `freq__`). On reconstruit un tableau pandas et on compte les colonnes par bloc.

<details><summary>Correction</summary>

```python
noms = preprocess.get_feature_names_out()                                             # noms des colonnes de sortie
Xt_train_df = pd.DataFrame(Xt_train, columns=noms, index=X_train.index)               # tableau pandas lisible
print(Xt_train_df.shape)
print(pd.Series([n.split("__")[0] for n in noms]).value_counts())                     # nombre de colonnes par bloc (préfixe)
print(Xt_train_df.iloc[:3, :8].round(2))                                              # aperçu : 3 lignes, 8 premières colonnes
# add_indicator ajoute une colonne "missingindicator_..." pour chaque variable numérique
# ayant eu des manquants dans le train.
```

</details>

**Ce que vous devez constater** : les 25 colonnes se répartissent en 12 pour le one-hot des variables nominales, 11 pour les numériques (6 variables + 5 indicateurs de manquement), 1 pour la note ESG et 1 pour la fréquence de l'équipe. Les indicateurs de manquement sont eux aussi standardisés (valeurs de -0,19 ou -0,23 au lieu de 0/1) : sans conséquence pour un modèle.

### Exercice 6.3 : valider avec un modèle simple

**Avant de coder.** On colle le pré-traitement et un modèle dans **un seul** `Pipeline` : `fit` apprend tout sur le train, et `score` mesure l'**accuracy** (la part de bonnes prédictions) sur le test. Pour savoir si le résultat est bon, on le compare à un modèle « bête » qui prédit toujours la classe la plus fréquente.

Entraînez une régression logistique dans un pipeline complet et mesurez l'accuracy sur le test.

<details><summary>Correction</summary>

```python
modele = Pipeline([("prep", preprocess),                                 # étape 1 : le pré-traitement
                   ("clf", LogisticRegression(max_iter=1000))])           # étape 2 : le modèle de classification
modele.fit(X_train, y_train)                                              # tout est ajusté sur le train
acc = modele.score(X_test, y_test)                                        # accuracy sur le test

base = max(y_test.mean(), 1 - y_test.mean())                              # accuracy d'un modèle qui prédit toujours la classe majoritaire
print(f"Accuracy modèle : {acc:.3f} | référence : {base:.3f}")
# Le pipeline garantit que les mêmes transformations sont appliquées en production.
# L'objectif ici n'est pas la performance : c'est de valider que la préparation produit un jeu exploitable.
```

</details>

**Ce que vous devez constater** : le modèle atteint **63,3 %** de bonnes prédictions contre **55 %** pour le modèle qui prédit toujours la classe majoritaire. L'écart est modeste et repose sur 60 fonds de test : l'objectif ici est de valider que la préparation produit un jeu exploitable, pas d'optimiser la performance.

# Module 7 : Mini-projet, jeu de données prêt pour un modèle

## Avant de coder

**Contexte.** Votre responsable veut une **fonction réutilisable** qui transforme chaque mois la base brute en jeu prêt pour le modèle, et un **journal des décisions** de préparation (pour la traçabilité et l'audit).

**Livrables.**

1. `nettoyer_marqueurs(df)` : remplace les marqueurs déguisés par `NaN` **et** invalide les valeurs impossibles (SRI hors de 1 à 7, frais supérieurs à 5 %, encours négatif ou nul : ce sont les **règles métier** de l'atelier 4).
2. `decisions` : un tableau « colonne, problème, traitement choisi, justification ».
3. Le jeu transformé exporté en CSV avec la cible.
4. 3 lignes de commentaire sur les risques (fuite de données, nouvelles modalités, dérive).

**Grille** : fonction réutilisable /5, journal des décisions /5, export /2, absence de fuite /5, commentaire /3.

### Mini-projet

Réalisez les 4 livrables.

<details><summary>Correction</summary>

```python
MARQUEURS = {"n.d.": np.nan, "NC": np.nan, "-999": np.nan, -999: np.nan, "": np.nan}    # tous les marqueurs déguisés connus

def nettoyer_marqueurs(data):
    """Remplace les marqueurs déguisés par NaN et invalide les valeurs hors domaine."""
    d = data.replace(MARQUEURS).copy()                           # marqueurs -> NaN, sur une copie
    d.loc[~d["sri"].between(1, 7), "sri"] = np.nan               # SRI hors de 1 à 7 -> NaN (~ inverse la condition)
    d.loc[d["frais_pct"] > 5, "frais_pct"] = np.nan              # frais > 5 % : impossible, on invalide
    d.loc[d["encours_meur"] <= 0, "encours_meur"] = np.nan       # encours non positif : on invalide
    return d

brut = pd.read_csv("fonds_bruts.csv")                            # base brute
propre = nettoyer_marqueurs(brut)                                # base nettoyée

# Même pipeline que le module 6, appliqué à la base nettoyée
X = propre[num + esg + nom + freq_cols]                          # variables explicatives
y = propre[cible]                                                # cible
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)   # séparation train/test
Xtr_t = preprocess.fit_transform(Xtr, ytr)                       # apprentissage sur le train
Xte_t = preprocess.transform(Xte)                                # application au test

noms = preprocess.get_feature_names_out()                        # noms des colonnes
sortie = pd.concat([pd.DataFrame(Xtr_t, columns=noms, index=Xtr.index).assign(jeu="train", cible=ytr),   # train + colonne « jeu » + cible
                    pd.DataFrame(Xte_t, columns=noms, index=Xte.index).assign(jeu="test", cible=yte)])   # test
sortie.to_csv("fonds_prepares.csv", index=False)                 # export
print(sortie.shape, sortie["jeu"].value_counts().to_dict())

decisions = pd.DataFrame([                                       # journal des décisions
    ["volatilite_pct", "-999 = pas de donnée", "remplacé par NaN puis médiane + indicateur", "valeur sentinelle, médiane robuste"],
    ["domicile", "\"NC\" déguisé", "NaN puis mode, one-hot (drop first)", "peu de modalités, sans ordre"],
    ["esg_note", "NaN et \"n.d.\"", "mode puis encodage ordinal A à G", "variable ordinale, ordre explicite"],
    ["frais_pct", "manquants surtout en immobilier", "médiane + indicateur (ou médiane par classe)", "manquement lié à la classe d'actifs"],
    ["encours_meur", "asymétrique", "médiane", "moyenne sensible aux gros fonds"],
    ["equipe_gestion", "24 modalités", "frequency encoding appris sur le train", "évite 24 colonnes creuses"],
    ["isin", "identifiant", "exclu des variables explicatives", "aucune valeur prédictive, risque de surapprentissage"],
], columns=["colonne", "problème", "traitement", "justification"])
print(decisions)
decisions.to_csv("journal_preparation.csv", index=False)         # export du journal
# Commentaire : tous les paramètres (médianes, modalités, fréquences, échelles) sont appris sur le train
# pour éviter la fuite. Une nouvelle modalité en production est ignorée (one-hot) ou encodée à 0 (fréquence).
# Surveiller la dérive : si la part de valeurs manquantes ou la distribution change, ré-entraîner et re-valider.
```

</details>

**Ce que vous devez constater** : le jeu exporté contient **300 lignes et 27 colonnes** (25 variables préparées, plus `jeu` et `cible`), réparties en 240 lignes train et 60 lignes test. Le journal des décisions garde la trace de chaque choix.

# Module 8 : QCM de validation

1. `df.isna().sum()` compte-t-il les valeurs `"n.d."` ? a) oui b) non, seulement les NaN réels c) uniquement dans les colonnes texte d) uniquement les nombres
2. Pour remplacer des manquants dans une variable très asymétrique (encours) : a) la moyenne b) la médiane c) zéro d) le maximum
3. Pour imputer des frais manquants liés à la classe d'actifs : a) `groupby(...).transform("median")` b) `dropna()` c) `df.max()` d) `factorize`
4. Le label encoding d'une variable nominale avec un modèle linéaire pose le problème : a) trop de colonnes b) un ordre artificiel entre modalités c) des NaN d) un temps de calcul long
5. `drop_first=True` dans `get_dummies` sert à : a) trier b) éviter la colinéarité parfaite c) supprimer les NaN d) accélérer
6. Le frequency encoding : a) produit une colonne par modalité b) peut donner la même valeur à deux modalités différentes c) nécessite une cible d) ne fonctionne qu'avec des nombres
7. Où ajuster (`fit`) l'imputeur et l'encodeur ? a) sur toutes les données b) sur le test c) sur le train uniquement d) sur la cible
8. Que fait `OneHotEncoder(handle_unknown="ignore")` face à une modalité inconnue ? a) erreur b) toutes les colonnes à 0 c) la moyenne d) supprime la ligne
9. Pourquoi ajouter un indicateur « _manquant » ? a) pour trier b) car l'absence d'une information peut elle-même être un signal c) pour supprimer les NaN d) pour accélérer le modèle
10. Une fuite de données (*data leakage*) désigne : a) une perte de fichier b) l'utilisation d'informations du test pendant la préparation, qui rend les résultats trop optimistes c) un outlier d) une valeur manquante

<details><summary>Correction</summary>

**Corrigé** : 1-b, 2-b, 3-a, 4-b, 5-b, 6-b, 7-c, 8-b, 9-b, 10-b.

</details>

## Bonnes pratiques

- **Convertir les marqueurs déguisés en `NaN`** avant tout comptage.
- **Comprendre pourquoi** les données manquent avant de choisir un remplacement.
- **Ne jamais encoder un identifiant** (ISIN, numéro de client).
- **Ajuster tous les pré-traitements sur le train uniquement**, via un `Pipeline`.
- **Documenter chaque décision** (journal de préparation) pour la traçabilité.
- **Valider avec le métier** : un « manquant » peut avoir une signification.

## Extensions possibles

- Target encoding avec validation croisée et lissage.
- `IterativeImputer` (imputation multivariée).
- Regroupement des modalités rares dans « Autres ».
- Détection de dérive des variables entre le train et la production.
- Passage à `category_encoders` pour tester d'autres encodages (binary, hashing).
