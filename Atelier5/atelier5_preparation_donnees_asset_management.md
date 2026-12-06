# Atelier 5 : Préparation des données : valeurs manquantes et encodage des variables catégorielles

**Public** : gérants d'actifs, analystes, data analysts (niveau débutant à intermédiaire en Python)
**Durée** : 1 journée (environ 6 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections
**Prérequis** : Atelier 1 (pandas), Atelier 4 (outliers)

**Contexte fil rouge** : l'équipe data d'un gérant d'actifs européen prépare une base de 300 fonds pour prédire si un fonds aura une collecte nette positive le trimestre suivant. Les données brutes contiennent des valeurs manquantes (vraies et déguisées) et des variables catégorielles (classe d'actifs, devise, domicile, note ESG, équipe de gestion) que les modèles ne savent pas lire telles quelles.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les choix d'imputation et d'encodage sont pédagogiques : en projet réel, ils se valident avec le métier et par la performance du modèle.

## Objectifs pédagogiques

1. Diagnostiquer les valeurs manquantes : comptage, pourcentage, marqueurs déguisés (`"N/A"`, `-999`, `"NC"`).
2. Distinguer les mécanismes de manquement (aléatoire ou lié à une autre variable) et choisir un traitement.
3. Traiter les valeurs nulles : suppression (`dropna`), remplacement (`fillna`) par constante, moyenne, médiane, mode, médiane par groupe, indicateur de manquement.
4. Appliquer le **label encoding** (`LabelEncoder`, `factorize`, `OrdinalEncoder`) et l'encodage ordinal pour la note ESG.
5. Appliquer le **one-hot encoding** (`get_dummies`, `OneHotEncoder`) et éviter le piège de la colinéarité.
6. Appliquer le **frequency encoding** pour une variable à nombreuses modalités.
7. Éviter la fuite de données (*data leakage*) : ajuster les transformations sur l'échantillon d'entraînement uniquement.
8. Assembler le tout dans un `ColumnTransformer` / `Pipeline` reproductible.

## Choisir le bon encodage

| Variable | Exemple | Type | Encodage conseillé |
|---|---|---|---|
| Nominale, peu de modalités | classe d'actifs, devise, domicile | sans ordre | one-hot |
| Ordinale | note ESG (A à G), SRI | ordre naturel | ordinal (ordre explicite) |
| Nominale, nombreuses modalités | équipe de gestion (30) | sans ordre | frequency encoding (ou target encoding avec validation croisée) |
| Cible binaire | collecte positive | oui/non | 0/1 |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et génération des données brutes | 15 min |
| 1 | Diagnostic des valeurs manquantes | 50 min |
| 2 | Traitement des valeurs nulles | 80 min |
| 3 | Label encoding et encodage ordinal | 50 min |
| 4 | One-hot encoding | 50 min |
| 5 | Frequency encoding | 40 min |
| 6 | Pipeline sans fuite de données | 50 min |
| 7 | Mini-projet : jeu de données prêt pour un modèle | 40 min |
| 8 | QCM et bilan | 15 min |

## Module 0 : Mise en place

**Explication** : on génère 300 fonds, une cible `collecte_positive`, puis on injecte des valeurs manquantes de plusieurs natures : `NaN` classiques, manquants liés à la classe d'actifs (frais manquants surtout pour l'immobilier), et marqueurs déguisés (`"N/A"`, `"NC"`, `-999`).

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (LabelEncoder, OrdinalEncoder, OneHotEncoder, StandardScaler)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(42)       # graine : résultats reproductibles
```

```python
n = 300
classes_liste = ["Actions", "Obligations", "Diversifié", "Monétaire", "Immobilier"]
params = {  # (perf moyenne %, volatilité %, frais %, SRI typique)
    "Actions": (8.0, 16.0, 1.40, 5), "Obligations": (3.0, 5.0, 0.80, 3),
    "Diversifié": (5.0, 9.0, 1.10, 4), "Monétaire": (2.5, 0.5, 0.20, 1),
    "Immobilier": (4.0, 7.0, 1.50, 4),
}
classe = rng.choice(classes_liste, n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
equipes = [f"Equipe_{i:02d}" for i in range(1, 31)]            # 30 équipes de gestion
p_equipe = rng.dirichlet(np.ones(30) * 0.5)                    # certaines équipes gèrent beaucoup plus de fonds

df = pd.DataFrame({
    "isin": [f"FR{rng.integers(10**9, 10**10)}" for _ in range(n)],
    "classe_actifs": classe,
    "devise": rng.choice(["EUR", "USD", "GBP", "JPY"], n, p=[0.70, 0.20, 0.06, 0.04]),
    "domicile": rng.choice(["France", "Luxembourg", "Irlande"], n, p=[0.50, 0.35, 0.15]),
    "style": rng.choice(["Actif", "Passif"], n, p=[0.6, 0.4]),
    "categorie_part": rng.choice(["Retail", "Institutionnel", "Salariale"], n, p=[0.5, 0.3, 0.2]),
    "equipe_gestion": rng.choice(equipes, n, p=p_equipe),
    "esg_note": rng.choice(list("ABCDEFG"), n, p=[0.05, 0.15, 0.25, 0.25, 0.15, 0.10, 0.05]),
    "encours_meur": np.round(rng.lognormal(6.3, 0.9, n), 1),
    "anciennete_ans": rng.integers(1, 25, n).astype(float),
})
df["volatilite_pct"] = [round(abs(rng.normal(params[c][1], params[c][1] * 0.15)), 2) for c in classe]
df["perf_1a_pct"]    = [round(rng.normal(params[c][0], params[c][1] * 0.5), 2) for c in classe]
df["frais_pct"]      = [round(max(0.05, rng.normal(params[c][2], 0.15)), 2) for c in classe]
df["sri"]            = [int(np.clip(params[c][3] + rng.integers(-1, 2), 1, 7)) for c in classe]

# Cible : collecte nette positive (plus probable avec bonne perf, frais bas, bonne note ESG)
esg_rang = df["esg_note"].map({k: i for i, k in enumerate("ABCDEFG")})
score = 0.20 * (df["perf_1a_pct"] - 4) - 0.8 * (df["frais_pct"] - 1) + 0.3 * (3 - esg_rang)
df["collecte_positive"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

# --- Injection des valeurs manquantes ---
def trouer(col, frac):
    df.loc[rng.random(n) < frac, col] = np.nan

trouer("perf_1a_pct", 0.06)
trouer("encours_meur", 0.04)
trouer("anciennete_ans", 0.05)
trouer("frais_pct", 0.03)
df.loc[(df["classe_actifs"] == "Immobilier") & (rng.random(n) < 0.40), "frais_pct"] = np.nan  # manquement lié à la classe
trouer("esg_note", 0.08)

# Marqueurs déguisés (pas de vrais NaN !)
df.loc[rng.random(n) < 0.04, "volatilite_pct"] = -999        # code "pas de donnée"
df.loc[rng.random(n) < 0.05, "domicile"] = "NC"
df.loc[rng.random(n) < 0.03, "esg_note"] = "N/A"

df_brut = df.copy()           # sauvegarde des données brutes
df_brut.to_csv("fonds_bruts.csv", index=False)
print(df_brut.shape)
```

## Module 1 : Diagnostic des valeurs manquantes

**Explication** : `isna()` ne détecte que les `NaN` réels. Les marqueurs déguisés (`"N/A"`, `-999`, `"NC"`) doivent d'abord être transformés en `NaN` avec `replace`. Ensuite on mesure le volume et on cherche **où** les données manquent.

### Exercice 1.1 : comptage naïf

1. Chargez `fonds_bruts.csv` dans `df`.
2. Affichez `info()` et le nombre de `NaN` par colonne avec `isna().sum()`.
3. Les colonnes `volatilite_pct`, `domicile` et `esg_note` vous semblent-elles complètes ? Vérifiez avec `describe()` et `value_counts()`.

<details><summary>Correction</summary>

```python
df = pd.read_csv("fonds_bruts.csv")
df.info()
print(df.isna().sum())

print(df["volatilite_pct"].describe())        # min = -999 : valeur sentinelle
print(df["domicile"].value_counts())          # "NC" est une modalité
print(df["esg_note"].value_counts(dropna=False))   # "N/A" en plus des NaN
# Les trois colonnes semblent complètes avec isna(), mais contiennent des manquants déguisés.
```

</details>

### Exercice 1.2 : convertir les marqueurs en vrais NaN

Remplacez `"N/A"`, `"NC"` et `-999` par `np.nan`. Recomptez ensuite les valeurs manquantes et calculez leur pourcentage par colonne.

<details><summary>Correction</summary>

```python
df = df.replace({"N/A": np.nan, "NC": np.nan, -999: np.nan})   # marqueurs -> vrais NaN

manquants = pd.DataFrame({
    "nb_nan": df.isna().sum(),
    "pourcentage": (df.isna().mean() * 100).round(1),
})
print(manquants[manquants["nb_nan"] > 0].sort_values("nb_nan", ascending=False))
```

</details>

### Exercice 1.3 : où manquent les données ?

1. Tracez le pourcentage de valeurs manquantes par colonne (barres).
2. Calculez le taux de valeurs manquantes de `frais_pct` par `classe_actifs`. Le manquement est-il aléatoire ?
3. Comparez la performance moyenne des fonds avec et sans `frais_pct` renseigné.

<details><summary>Correction</summary>

```python
(df.isna().mean() * 100).sort_values(ascending=False).head(8).plot(kind="bar", title="% de valeurs manquantes")
plt.ylabel("%")
plt.tight_layout()
plt.show()

print((df["frais_pct"].isna().groupby(df["classe_actifs"]).mean() * 100).round(1))
# L'immobilier concentre les frais manquants : le manquement dépend d'une autre variable
# (on parle de MAR, missing at random). Une imputation par la médiane globale serait biaisée.

print(df.groupby(df["frais_pct"].isna())["perf_1a_pct"].mean().round(2))
```

</details>

## Module 2 : Traitement des valeurs nulles

**Stratégies**

| Stratégie | Quand l'utiliser | Risque |
|---|---|---|
| Supprimer les lignes (`dropna`) | peu de manquants, hors cible | perte d'information, biais si le manquement n'est pas aléatoire |
| Supprimer la colonne | plus de 50 % de manquants et peu d'utilité | perte de variable |
| Constante (0, « Inconnu ») | le manquement a un sens métier | fausse les statistiques |
| Moyenne | variable symétrique, sans outlier | sensible aux outliers |
| Médiane | variable asymétrique ou avec outliers | réduit la variance |
| Mode | variable catégorielle | sur-représente la modalité dominante |
| Médiane par groupe | manquement lié à un groupe | nécessite un bon groupe |
| Indicateur `_manquant` | l'absence est informative | colonnes supplémentaires |
| KNN / modèle | corrélations fortes entre variables | coût, risque de fuite |

### Exercice 2.1 : suppression

1. Combien de lignes restent si on supprime toute ligne avec au moins un NaN (`dropna()`) ?
2. Combien si on ne supprime que les lignes où `perf_1a_pct` est manquant (`subset`) ?
3. Combien de lignes gardent au moins 10 valeurs renseignées (`thresh=10`) ?
4. Quel inconvénient voyez-vous ?

<details><summary>Correction</summary>

```python
print("Avant :", len(df))
print("dropna() global :", len(df.dropna()))
print("dropna(subset=['perf_1a_pct']) :", len(df.dropna(subset=["perf_1a_pct"])))
print("dropna(thresh=10) :", len(df.dropna(thresh=10)))   # 10 valeurs non nulles minimum sur la ligne
# Inconvénient : la suppression globale élimine une grande part des fonds et biaise l'échantillon
# (notamment les fonds immobiliers, qui ont plus de frais manquants).
```

</details>

### Exercice 2.2 : remplacement par statistique

Sur une copie `d = df.copy()` :

1. Remplacez les `perf_1a_pct` manquants par la **moyenne**.
2. Remplacez les `encours_meur` manquants par la **médiane** (variable asymétrique).
3. Remplacez les `domicile` et `esg_note` manquants par le **mode**.
4. Remplacez les `anciennete_ans` manquants par `0`. Cette valeur est-elle pertinente ?

<details><summary>Correction</summary>

```python
d = df.copy()

d["perf_1a_pct"] = d["perf_1a_pct"].fillna(d["perf_1a_pct"].mean())            # moyenne
d["encours_meur"] = d["encours_meur"].fillna(d["encours_meur"].median())       # médiane : encours asymétrique
d["domicile"] = d["domicile"].fillna(d["domicile"].mode()[0])                  # mode (mode() renvoie une Series)
d["esg_note"] = d["esg_note"].fillna(d["esg_note"].mode()[0])
d["anciennete_ans"] = d["anciennete_ans"].fillna(0)

print(d[["perf_1a_pct", "encours_meur", "anciennete_ans"]].isna().sum())
# 0 an d'ancienneté est trompeur : un fonds ne peut pas avoir 0 an ici (minimum 1).
# La médiane serait plus cohérente ; 0 ne convient que si le manquement signifie vraiment "aucune".
```

</details>

### Exercice 2.3 : médiane par classe d'actifs

Remplacez les `frais_pct` et `volatilite_pct` manquants par la **médiane de leur classe d'actifs** (`groupby` + `transform`). Comparez avec une médiane globale pour les frais de l'immobilier.

<details><summary>Correction</summary>

```python
d = df.copy()
for col in ["frais_pct", "volatilite_pct"]:
    mediane_groupe = d.groupby("classe_actifs")[col].transform("median")   # une valeur par ligne, selon sa classe
    d[col] = d[col].fillna(mediane_groupe)

print(d[["frais_pct", "volatilite_pct"]].isna().sum())
print("Médiane globale frais :", round(df["frais_pct"].median(), 2))
print("Médiane frais Immobilier :", round(df.loc[df["classe_actifs"] == "Immobilier", "frais_pct"].median(), 2))
# La médiane de groupe respecte la réalité de chaque classe (immobilier plus cher que monétaire),
# alors que la médiane globale sous-estimerait les frais de l'immobilier.
```

</details>

### Exercice 2.4 : indicateur de manquement

Ajoutez les colonnes `esg_manquant` et `frais_manquant` (0/1) avant l'imputation. Pourquoi est-ce utile pour un modèle ?

<details><summary>Correction</summary>

```python
d = df.copy()
d["esg_manquant"] = d["esg_note"].isna().astype(int)
d["frais_manquant"] = d["frais_pct"].isna().astype(int)

print(d[["esg_manquant", "frais_manquant"]].mean().round(3))
print(d.groupby("esg_manquant")["collecte_positive"].mean().round(3))
# L'absence d'information peut elle-même être un signal (ex. un fonds sans note ESG est peut-être
# moins suivi). L'indicateur permet au modèle de l'exploiter après imputation de la valeur.
```

</details>

### Exercice 2.5 : imputation avec scikit-learn

1. Avec `SimpleImputer(strategy="median")`, imputez les colonnes numériques de `df`.
2. Avec `KNNImputer(n_neighbors=5)`, faites de même sur `perf_1a_pct`, `volatilite_pct`, `frais_pct`, `sri`.
3. Comparez les valeurs imputées pour les premiers fonds avec `frais_pct` manquant.

<details><summary>Correction</summary>

```python
cols_num = ["encours_meur", "anciennete_ans", "volatilite_pct", "perf_1a_pct", "frais_pct", "sri"]

imp_med = SimpleImputer(strategy="median")
X_med = pd.DataFrame(imp_med.fit_transform(df[cols_num]), columns=cols_num, index=df.index)

cols_knn = ["perf_1a_pct", "volatilite_pct", "frais_pct", "sri"]
imp_knn = KNNImputer(n_neighbors=5)                       # moyenne des 5 fonds les plus proches
X_knn = pd.DataFrame(imp_knn.fit_transform(df[cols_knn]), columns=cols_knn, index=df.index)

manquants_frais = df.index[df["frais_pct"].isna()][:5]
print(pd.DataFrame({"classe": df.loc[manquants_frais, "classe_actifs"],
                    "médiane": X_med.loc[manquants_frais, "frais_pct"],
                    "KNN": X_knn.loc[manquants_frais, "frais_pct"].round(2)}))
# KNN utilise la proximité de volatilité, de SRI et de performance : il retrouve mieux le niveau de frais
# propre à la classe d'actifs. Attention : les variables devraient être mises à l'échelle avant un KNN.
```

</details>

## Module 3 : Label encoding et encodage ordinal

**Explication** : le label encoding remplace chaque modalité par un entier (0, 1, 2...). Il est adapté aux **variables ordinales** (A < B < C) et aux modèles à arbres. Pour une variable nominale avec un modèle linéaire, il crée un ordre artificiel (« Obligations » = 2 serait « plus grand » que « Actions » = 0) : on préfère alors le one-hot.

### Exercice 3.1 : `LabelEncoder` et `factorize`

1. Encodez `classe_actifs` avec `LabelEncoder`. Affichez la correspondance (`classes_`).
2. Faites de même avec `pd.factorize`.
3. Que se passe-t-il pour un NaN ?

<details><summary>Correction</summary>

```python
le = LabelEncoder()
df["classe_label"] = le.fit_transform(df["classe_actifs"])          # entiers par ordre alphabétique
print(dict(zip(le.classes_, range(len(le.classes_)))))

codes, uniques = pd.factorize(df["classe_actifs"])                  # entiers par ordre d'apparition
print(list(uniques))

print(pd.factorize(pd.Series(["A", np.nan, "B"]))[0])               # NaN -> -1 avec factorize
# LabelEncoder n'accepte pas les NaN : il faut imputer avant.
# Rappel : l'ordre alphabétique (Actions=0, Diversifié=1...) n'a aucune signification financière.
```

</details>

### Exercice 3.2 : encodage ordinal de la note ESG

La note ESG va de A (meilleure) à G (moins bonne). 

1. Encodez-la avec un dictionnaire ordonné (A=1 ... G=7) via `map`. Que devient un NaN ?
2. Faites de même avec `OrdinalEncoder(categories=[...])` sur les valeurs non nulles.
3. Pourquoi imposer l'ordre est-il essentiel ?

<details><summary>Correction</summary>

```python
ordre = list("ABCDEFG")

# 1) dictionnaire : le NaN reste NaN (et sera imputé ensuite)
df["esg_ord"] = df["esg_note"].map({lettre: i + 1 for i, lettre in enumerate(ordre)})
print(df["esg_ord"].value_counts(dropna=False).sort_index())

# 2) OrdinalEncoder avec ordre explicite
oe = OrdinalEncoder(categories=[ordre])
valides = df[["esg_note"]].dropna()
df.loc[valides.index, "esg_ord2"] = oe.fit_transform(valides)[:, 0] + 1   # +1 pour partir de 1
print((df["esg_ord"].dropna() == df["esg_ord2"].dropna()).all())

# 3) Sans ordre explicite, OrdinalEncoder suit l'ordre alphabétique : ici il coïnciderait avec A..G,
# mais pour des libellés comme "Faible", "Moyen", "Élevé" l'ordre alphabétique serait faux.
```

</details>

### Exercice 3.3 : label encoding de la cible et des modalités ordonnées

Encodez `sri` (déjà numérique) comme variable ordinale. Vérifiez qu'il n'y a pas de valeur hors de 1 à 7. Pourquoi ne pas le one-hot encoder ?

<details><summary>Correction</summary>

```python
print(sorted(df["sri"].unique()))                       # contrôle de cohérence : 1 à 7
assert df["sri"].between(1, 7).all()
# SRI est déjà un entier ordonné : il porte une information de rang (risque croissant).
# Le one-hot ferait perdre cet ordre et multiplierait les colonnes pour rien.
```

</details>

## Module 4 : One-hot encoding

**Explication** : une colonne par modalité, valant 1 ou 0. Aucun ordre n'est imposé. Pour éviter la colinéarité parfaite (la somme des colonnes vaut toujours 1), on supprime une modalité (`drop_first=True`) avec les modèles linéaires.

### Exercice 4.1 : `pd.get_dummies`

1. Appliquez `get_dummies` à `classe_actifs` (type entier).
2. Refaites-le avec `drop_first=True`.
3. Que signifie une ligne avec toutes les colonnes à 0 ?

<details><summary>Correction</summary>

```python
dummies = pd.get_dummies(df["classe_actifs"], prefix="classe", dtype=int)
print(dummies.head())
print(dummies.sum(axis=1).unique())                     # 1 partout : une seule modalité active

dummies_df = pd.get_dummies(df["classe_actifs"], prefix="classe", drop_first=True, dtype=int)
print(dummies_df.columns.tolist())
# Avec drop_first, une ligne de zéros correspond à la modalité supprimée (ici "Actions", première par ordre alphabétique).
```

</details>

### Exercice 4.2 : plusieurs colonnes et valeurs manquantes

Appliquez `get_dummies` à `devise`, `domicile`, `style` et `categorie_part` avec `dummy_na=True` pour `domicile`. Combien de colonnes obtenez-vous ?

<details><summary>Correction</summary>

```python
cols_nominales = ["devise", "domicile", "style", "categorie_part"]
dum = pd.get_dummies(df[cols_nominales], dummy_na=True, dtype=int)   # une colonne _nan par variable
print(dum.shape)
print(dum.columns.tolist())
# dummy_na=True crée une colonne par variable, même sans manquants (colonne de zéros inutile).
# Une alternative plus propre : imputer par "Inconnu" ou par le mode avant l'encodage.
```

</details>

### Exercice 4.3 : `OneHotEncoder` de scikit-learn

1. Ajustez un `OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)` sur `domicile` (après imputation par le mode).
2. Transformez un nouveau fonds dont le domicile est « Suisse » (inconnu). Que se passe-t-il ?
3. Quel avantage face à `get_dummies` ?

<details><summary>Correction</summary>

```python
domicile_imp = df[["domicile"]].fillna(df["domicile"].mode()[0])

ohe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
ohe.fit(domicile_imp)                                       # apprend les modalités
print(ohe.get_feature_names_out())

print(ohe.transform(pd.DataFrame({"domicile": ["Suisse"]})))   # modalité inconnue : toutes les colonnes à 0
# Avantage : l'encodeur mémorise les colonnes apprises et s'applique de façon identique à de nouvelles données
# (test, production). get_dummies recalcule les colonnes sur chaque jeu et peut les désaligner.
```

</details>

### Exercice 4.4 : explosion de dimension

Combien de colonnes crée le one-hot de `equipe_gestion` (30 équipes) ? Et celui de `isin` ? Pourquoi est-ce un problème ?

<details><summary>Correction</summary>

```python
print(pd.get_dummies(df["equipe_gestion"]).shape[1], "colonnes pour equipe_gestion")
print(pd.get_dummies(df["isin"]).shape[1], "colonnes pour isin")
# Un identifiant (isin) ne doit JAMAIS être encodé : 300 colonnes pour 300 lignes, aucune généralisation possible.
# Avec 30 équipes, on obtient 30 colonnes creuses : pour une variable à nombreuses modalités,
# on utilise plutôt le frequency encoding (module suivant).
```

</details>

## Module 5 : Frequency encoding

**Explication** : chaque modalité est remplacée par sa fréquence (ou son nombre d'occurrences) dans les données d'entraînement. Une seule colonne, adaptée aux variables à nombreuses modalités. **Limite** : deux modalités différentes ayant la même fréquence reçoivent la même valeur. Une modalité inconnue est encodée à 0.

### Exercice 5.1 : frequency encoding de l'équipe de gestion

1. Calculez la fréquence de chaque équipe (`value_counts(normalize=True)`).
2. Créez `equipe_freq` avec `map`.
3. Vérifiez que la somme des fréquences vaut 1 et affichez les 5 équipes les plus fréquentes.

<details><summary>Correction</summary>

```python
freq = df["equipe_gestion"].value_counts(normalize=True)       # proportion de fonds par équipe
df["equipe_freq"] = df["equipe_gestion"].map(freq)

print(round(freq.sum(), 6))              # 1.0
print(freq.head(5).round(3))
print(df[["equipe_gestion", "equipe_freq"]].head())
```

</details>

### Exercice 5.2 : collisions et interprétation

1. Combien de fréquences distinctes obtient-on pour 30 équipes ?
2. Quelles équipes partagent la même fréquence ? Que cela implique-t-il ?
3. Comparez le taux de collecte positive par `equipe_freq` (en 3 tranches `pd.qcut`).

<details><summary>Correction</summary>

```python
print(freq.nunique(), "fréquences distinctes pour", len(freq), "équipes")

doublons = freq[freq.duplicated(keep=False)].sort_values()
print(doublons)       # équipes indistinguables après encodage

tranches = pd.qcut(df["equipe_freq"], 3, labels=["Rare", "Moyenne", "Fréquente"], duplicates="drop")
print(df.groupby(tranches, observed=True)["collecte_positive"].mean().round(3))
# Le frequency encoding perd l'identité de l'équipe : deux équipes de même taille sont confondues.
# Il mesure la "taille" ou la "popularité" de la modalité, utile si cela a un lien avec la cible.
```

</details>

### Exercice 5.3 : fréquence et nombre d'occurrences, sans fuite de données

1. Séparez les données en train/test (80/20, `random_state=42`).
2. Calculez les fréquences **sur le train uniquement**.
3. Appliquez-les au train et au test. Que faire des équipes absentes du train ?

<details><summary>Correction</summary>

```python
train, test = train_test_split(df, test_size=0.2, random_state=42)

freq_train = train["equipe_gestion"].value_counts(normalize=True)      # appris sur le train seulement
train = train.assign(equipe_freq=train["equipe_gestion"].map(freq_train))
test = test.assign(equipe_freq=test["equipe_gestion"].map(freq_train).fillna(0))   # inconnue -> 0

print("Équipes du test absentes du train :", set(test["equipe_gestion"]) - set(train["equipe_gestion"]))
print(test["equipe_freq"].isna().sum(), "NaN restants")
# Calculer les fréquences sur toutes les données ferait "voir" le test au pré-traitement : c'est une fuite.
```

</details>

## Module 6 : Pipeline sans fuite de données

**Principe** : toute transformation qui apprend quelque chose (médiane, modalités, fréquences, moyenne et écart-type) doit être ajustée (`fit`) sur le **train** puis appliquée (`transform`) au **test**. `ColumnTransformer` et `Pipeline` automatisent cela.

```python
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Remplace chaque modalité par sa fréquence dans les données d'entraînement."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.colonnes_ = list(X.columns)
        self.freqs_ = {c: X[c].value_counts(normalize=True) for c in self.colonnes_}   # appris sur le train
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.colonnes_)
        sortie = pd.DataFrame({c: X[c].map(self.freqs_[c]).fillna(0) for c in self.colonnes_})  # inconnu -> 0
        return sortie.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.colonnes_])
```

### Exercice 6.1 : assembler le `ColumnTransformer`

Construisez un pré-traitement qui applique :

- **numériques** : imputation par la médiane (avec indicateur de manquement), puis standardisation ;
- **ESG** : imputation par le mode, puis encodage ordinal A à G ;
- **nominales** (`classe_actifs`, `devise`, `domicile`, `style`, `categorie_part`) : imputation par le mode, puis one-hot ;
- **équipe de gestion** : frequency encoding.

Séparez train/test (80/20, stratifié sur la cible), ajustez sur le train et transformez le test. Affichez les dimensions.

<details><summary>Correction</summary>

```python
cible = "collecte_positive"
num = ["encours_meur", "anciennete_ans", "volatilite_pct", "perf_1a_pct", "frais_pct", "sri"]
esg = ["esg_note"]
nom = ["classe_actifs", "devise", "domicile", "style", "categorie_part"]
freq_cols = ["equipe_gestion"]

X = df[num + esg + nom + freq_cols]
y = df[cible]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pre_num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
pre_esg = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ord", OrdinalEncoder(categories=[list("ABCDEFG")]))])
pre_nom = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))])

preprocess = ColumnTransformer([
    ("num", pre_num, num),
    ("esg", pre_esg, esg),
    ("nom", pre_nom, nom),
    ("freq", FrequencyEncoder(), freq_cols),
])

Xt_train = preprocess.fit_transform(X_train, y_train)     # fit uniquement sur le train
Xt_test = preprocess.transform(X_test)                    # le test est seulement transformé
print(Xt_train.shape, Xt_test.shape)
print(np.isnan(Xt_train).sum(), np.isnan(Xt_test).sum())  # 0 : plus aucun NaN
```

</details>

### Exercice 6.2 : inspecter les colonnes produites

Affichez les noms des colonnes de sortie (`get_feature_names_out`) et construisez un DataFrame `Xt_train_df`. Combien de colonnes viennent de chaque bloc ?

<details><summary>Correction</summary>

```python
noms = preprocess.get_feature_names_out()
Xt_train_df = pd.DataFrame(Xt_train, columns=noms, index=X_train.index)
print(Xt_train_df.shape)
print(pd.Series([n.split("__")[0] for n in noms]).value_counts())    # préfixe = nom du bloc
print(Xt_train_df.iloc[:3, :8].round(2))
# add_indicator ajoute une colonne "missingindicator_..." pour chaque variable numérique
# ayant eu des manquants dans le train.
```

</details>

### Exercice 6.3 : valider avec un modèle simple

Entraînez une régression logistique dans un `Pipeline` complet (pré-traitement + modèle) et mesurez l'accuracy sur le test. Comparez avec un modèle qui prédit toujours la classe majoritaire.

<details><summary>Correction</summary>

```python
modele = Pipeline([("prep", preprocess),
                   ("clf", LogisticRegression(max_iter=1000))])
modele.fit(X_train, y_train)                         # tout est ajusté sur le train
acc = modele.score(X_test, y_test)

base = max(y_test.mean(), 1 - y_test.mean())          # accuracy d'un modèle qui prédit toujours la classe majoritaire
print(f"Accuracy modèle : {acc:.3f} | référence : {base:.3f}")
# Le pipeline garantit que les mêmes transformations sont appliquées en production.
# L'objectif ici n'est pas la performance : c'est de valider que la préparation produit un jeu exploitable.
```

</details>

## Module 7 : Mini-projet, jeu de données prêt pour un modèle

**Contexte** : votre responsable veut une fonction réutilisable qui transforme chaque mois la base brute en jeu prêt pour le modèle, et un journal des décisions de préparation.

**Livrable** :

1. Une fonction `nettoyer_marqueurs(df)` qui remplace les marqueurs déguisés par `NaN` et contrôle les valeurs impossibles (par exemple `sri` hors de 1 à 7).
2. Un tableau `decisions` (colonne, problème, traitement choisi, justification).
3. Le jeu transformé exporté en CSV (`fonds_prepares.csv`) avec la cible.
4. 3 lignes de commentaire sur les risques (fuite de données, modalités nouvelles, drift).

**Grille** : fonction réutilisable /5, journal des décisions /5, export /2, absence de fuite /5, commentaire /3.

### Mini-projet

Réalisez les 4 livrables.

<details><summary>Correction</summary>

```python
MARQUEURS = {"N/A": np.nan, "NC": np.nan, "-999": np.nan, -999: np.nan, "": np.nan}

def nettoyer_marqueurs(data):
    """Remplace les marqueurs déguisés par NaN et invalide les valeurs hors domaine."""
    d = data.replace(MARQUEURS).copy()
    d.loc[~d["sri"].between(1, 7), "sri"] = np.nan              # SRI doit être entre 1 et 7
    d.loc[d["frais_pct"] > 5, "frais_pct"] = np.nan             # frais > 5 % : impossible, on invalide
    d.loc[d["encours_meur"] <= 0, "encours_meur"] = np.nan      # encours non positif
    return d

brut = pd.read_csv("fonds_bruts.csv")
propre = nettoyer_marqueurs(brut)

# Même pipeline que le module 6, appliqué à la base nettoyée
X = propre[num + esg + nom + freq_cols]
y = propre[cible]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
Xtr_t = preprocess.fit_transform(Xtr, ytr)
Xte_t = preprocess.transform(Xte)

noms = preprocess.get_feature_names_out()
sortie = pd.concat([pd.DataFrame(Xtr_t, columns=noms, index=Xtr.index).assign(jeu="train", cible=ytr),
                    pd.DataFrame(Xte_t, columns=noms, index=Xte.index).assign(jeu="test", cible=yte)])
sortie.to_csv("fonds_prepares.csv", index=False)
print(sortie.shape, sortie["jeu"].value_counts().to_dict())

decisions = pd.DataFrame([
    ["volatilite_pct", "-999 = pas de donnée", "remplacé par NaN puis médiane + indicateur", "valeur sentinelle, médiane robuste"],
    ["domicile", "\"NC\" déguisé", "NaN puis mode, one-hot (drop first)", "peu de modalités, sans ordre"],
    ["esg_note", "NaN et \"N/A\"", "mode puis encodage ordinal A à G", "variable ordinale, ordre explicite"],
    ["frais_pct", "manquants surtout en immobilier", "médiane + indicateur (ou médiane par classe)", "manquement lié à la classe d'actifs"],
    ["encours_meur", "asymétrique", "médiane", "moyenne sensible aux gros fonds"],
    ["equipe_gestion", "30 modalités", "frequency encoding appris sur le train", "évite 30 colonnes creuses"],
    ["isin", "identifiant", "exclu des variables explicatives", "aucune valeur prédictive, risque de surapprentissage"],
], columns=["colonne", "problème", "traitement", "justification"])
print(decisions)
decisions.to_csv("journal_preparation.csv", index=False)
# Commentaire : tous les paramètres (médianes, modalités, fréquences, échelles) sont appris sur le train
# pour éviter la fuite. Une nouvelle modalité en production est ignorée (one-hot) ou encodée à 0 (fréquence).
# Surveiller la dérive : si la part de valeurs manquantes ou la distribution change, ré-entraîner et re-valider.
```

</details>

## Module 8 : QCM de validation

1. `df.isna().sum()` compte-t-il les valeurs `"N/A"` ? a) oui b) non, seulement les NaN réels c) uniquement dans les colonnes texte d) uniquement les nombres
2. Pour remplacer des manquants dans une variable très asymétrique (encours) : a) la moyenne b) la médiane c) zéro d) le maximum
3. Pour imputer des frais manquants liés à la classe d'actifs : a) `groupby(...).transform("median")` b) `dropna()` c) `df.max()` d) `factorize`
4. Le label encoding d'une variable nominale avec un modèle linéaire pose le problème : a) trop de colonnes b) un ordre artificiel entre modalités c) des NaN d) un temps de calcul long
5. `drop_first=True` dans `get_dummies` sert à : a) trier b) éviter la colinéarité parfaite c) supprimer les NaN d) accélérer
6. Le frequency encoding : a) produit une colonne par modalité b) peut donner la même valeur à deux modalités différentes c) nécessite une cible d) ne fonctionne qu'avec des nombres
7. Où ajuster (`fit`) l'imputeur et l'encodeur ? a) sur toutes les données b) sur le test c) sur le train uniquement d) sur la cible
8. Que fait `OneHotEncoder(handle_unknown="ignore")` face à une modalité inconnue ? a) erreur b) toutes les colonnes à 0 c) la moyenne d) supprime la ligne

**Corrigé** : 1-b, 2-b, 3-a, 4-b, 5-b, 6-b, 7-c, 8-b.

## Bonnes pratiques

- Convertir les marqueurs déguisés en `NaN` avant tout comptage.
- Comprendre pourquoi les données manquent avant de choisir un remplacement.
- Ne jamais encoder un identifiant (ISIN, numéro de client).
- Ajuster tous les pré-traitements sur le train uniquement, via un `Pipeline`.
- Documenter chaque décision (journal de préparation) pour la traçabilité.
- Valider avec le métier : un « manquant » peut avoir une signification.

## Extensions possibles

- Target encoding avec validation croisée et lissage.
- `IterativeImputer` (imputation multivariée).
- Regroupement des modalités rares dans « Autres ».
- Détection de dérive des variables entre le train et la production.
- Passage à `category_encoders` pour tester d'autres encodages (binary, hashing).
