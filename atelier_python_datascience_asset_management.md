# Atelier Python pour la Data Science : analyser un univers de fonds en gestion d'actifs

**Public** : gérants d'actifs, analystes, équipes de gestion de portefeuille (niveau débutant à intermédiaire)
**Durée** : 1 jour (environ 7 h) ou 2 demi-journées
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections

**Contexte fil rouge** : vous rejoignez une équipe de gestion d'un gérant d'actifs européen. Vous analysez un univers de fonds (encours, performance, risque, frais, ESG) et les flux de souscriptions et rachats par canal de distribution.

> Les données sont **fictives**, générées pour l'atelier. Elles ne proviennent pas d'Amundi. Les formules et paramètres (ex. taux sans risque de 2 %) sont pédagogiques et non une méthodologie de production.

## Objectifs pédagogiques

1. Écrire des fonctions et utiliser `lambda`, `map`, `filter` sur des séries de rendements.
2. Extraire ISIN, e-mails et téléphones de textes libres avec `re`.
3. Charger, explorer et contrôler un jeu de données avec pandas.
4. Sélectionner (`[]`, `loc`, `iloc`) et trier un DataFrame.
5. Créer des variables métier : tranches d'encours, ratio de Sharpe simplifié, fonds surperformants.
6. Agréger (`groupby`, `agg`, `pivot_table`) et fusionner (`merge`).
7. Analyser des flux dans le temps (`datetime`) et les visualiser avec matplotlib.
8. Produire une fiche de synthèse exportable.

## Correspondance avec les ateliers sources

| Source | Notion d'origine | Transposition gestion d'actifs |
|---|---|---|
| Python101 | indentation, listes, slicing | séries de rendements mensuels |
| Atelier 1 | `apply`, `lambda`, `math.sqrt` | variance → volatilité, annualisation |
| Atelier 1 | `re.findall` | extraction d'ISIN, e-mails, téléphones |
| Atelier 1 | `map`, `filter`, `range` | mois gagnants, carrés des rendements |
| Atelier 2 | `read_csv`, `head`, `tail`, `shape`, `size` | chargement de l'univers de fonds |
| Atelier 2 | colonnes, `iloc`, sous-DataFrame | extraction de colonnes clés |
| Atelier 2 | `sort_values`, `value_counts`, bar, hist | répartition par classe, distribution SRI |
| Programme Pandas | `cut`, filtres, `quantile` | tranches d'encours, fonds surperformants |
| Programme Pandas | `groupby`, `agg` | performance et frais par classe d'actifs |
| Programme Pandas | `datetime`, `pivot_table`, `merge` | collecte nette par canal, parts de canal |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et génération des données | 20 min |
| 1 | Fonctions, lambda, map, filter | 60 min |
| 2 | Expressions régulières | 40 min |
| 3 | Chargement et exploration pandas | 50 min |
| 4 | Sélection, tri, comptages, graphiques | 60 min |
| 5 | Variables métier et agrégations | 70 min |
| 6 | Flux : dates, pivot, fusion | 70 min |
| 7 | Mini-projet : fiche de synthèse | 40 min |
| 8 | QCM et bilan | 20 min |

## Module 0 : Mise en place

**Objectif** : préparer l'environnement et générer deux jeux de données fictifs (`fonds.csv`, `flux.csv`).

**Explication** : on fixe une graine aléatoire (`seed`) pour que chaque participant obtienne les mêmes données. `fonds.csv` joue le rôle de `PastHires.csv` de l'atelier 2.

```python
# Bibliothèques standard et data science
import math                      # fonctions mathématiques (sqrt...)
import re                        # expressions régulières
import numpy as np               # calcul numérique et tirages aléatoires
import pandas as pd              # manipulation de DataFrames
import matplotlib.pyplot as plt  # graphiques

# Générateur aléatoire reproductible : même seed = mêmes données pour tous
rng = np.random.default_rng(42)
```

```python
# --- Univers de fonds fictif ---
n = 40  # nombre de fonds
classes = ["Actions", "Obligations", "Diversifié", "Monétaire", "Immobilier"]

# Paramètres par classe : (perf moyenne %, volatilité %, frais %, SRI typique)
params = {
    "Actions":     (8.0, 16.0, 1.40, 5),
    "Obligations": (3.0,  5.0, 0.80, 3),
    "Diversifié":  (5.0,  9.0, 1.10, 4),
    "Monétaire":   (2.5,  0.5, 0.20, 1),
    "Immobilier":  (4.0,  7.0, 1.50, 4),
}

classe = rng.choice(classes, n)  # une classe d'actifs tirée au hasard par fonds

fonds = pd.DataFrame({
    "isin": [f"FR{rng.integers(10**9, 10**10)}" for _ in range(n)],   # code ISIN fictif
    "nom_fonds": [f"Fonds {c[:3].upper()} {i+1:02d}" for i, c in enumerate(classe)],
    "classe_actifs": classe,
    "style": rng.choice(["Actif", "Passif"], n, p=[0.6, 0.4]),        # gestion active/passive
    "encours_meur": rng.integers(50, 6000, n),                        # encours en M EUR
    "anciennete_ans": rng.integers(1, 25, n),
    "esg_note": rng.choice(list("ABCDEFG"), n),                       # note ESG de A à G
})

# Colonnes dépendantes de la classe d'actifs
fonds["volatilite_pct"] = [round(abs(rng.normal(params[c][1], params[c][1] * 0.15)), 2) for c in classe]
fonds["perf_1a_pct"]    = [round(rng.normal(params[c][0], params[c][1] * 0.5), 2) for c in classe]
fonds["frais_pct"]      = [round(max(0.05, rng.normal(params[c][2], 0.15)), 2) for c in classe]
fonds["sri"]            = [int(np.clip(params[c][3] + rng.integers(-1, 2), 1, 7)) for c in classe]

# Deux valeurs manquantes volontaires pour travailler le nettoyage
fonds.loc[[3, 17], "esg_note"] = np.nan

fonds.to_csv("fonds.csv", index=False)  # sauvegarde, comme PastHires.csv
```

```python
# --- Flux de souscriptions / rachats fictifs ---
m = 1000
debut = pd.Timestamp("2026-01-01")

flux = pd.DataFrame({
    # date-heure aléatoire sur environ 11 mois
    "datetime": debut + pd.to_timedelta(rng.integers(0, 333 * 24 * 60, m), unit="m"),
    "isin": rng.choice(fonds["isin"], m),                                  # fonds concerné
    "type": rng.choice(["Souscription", "Rachat"], m, p=[0.55, 0.45]),
    "canal": rng.choice(
        ["Réseaux partenaires", "Institutionnels et entreprises", "Assureurs", "Épargne salariale"],
        m, p=[0.30, 0.34, 0.19, 0.17]),
    "montant_keur": rng.integers(50, 5000, m),                             # montant en k EUR
})
flux.to_csv("flux.csv", index=False)

print(fonds.shape, flux.shape)   # contrôle : (40, 11) et (1000, 5)
```

## Module 1 : Fonctions, lambda, map et filter (atelier 1)

**Objectif** : appliquer une transformation à chaque élément d'une liste, réflexe de base avant pandas.

**Explication** : `apply(L, f)` renvoie la liste des `f(x)`. En Python, une fonction se passe comme une valeur. `lambda` crée une petite fonction anonyme.

```python
def apply(L, f):
    """Applique la fonction f à chaque élément de la liste L.

    Paramètres :
        L : liste des opérandes
        f : la fonction à appliquer
    Retourne :
        result : liste des résultats
    """
    result = []
    for i in range(len(L)):
        result.append(f(L[i]))   # on applique f à l'élément i
    return result

# Échauffement : écarts de suivi vs indice (en points)
ecarts_suivi = [1.2, -0.8, -0.5, 0.62]
print(apply(ecarts_suivi, abs))   # valeurs absolues
print(apply(ecarts_suivi, int))   # troncature entière
```

### Rappel Python101 : indentation et slicing

En Python, l'indentation fait partie de la syntaxe : elle délimite les blocs `if`, `for`, etc.

```python
rendements_mensuels = [0.012, -0.008, 0.021, 0.005, -0.015, 0.018]  # en décimal

for r in rendements_mensuels:        # boucle sur chaque rendement
    if r >= 0:                       # bloc indenté = exécuté si la condition est vraie
        print(f"{r:+.1%} : mois gagnant")
    else:
        print(f"{r:+.1%} : mois perdant")

print(rendements_mensuels[:3])    # 3 premiers mois
print(rendements_mensuels[-2:])   # 2 derniers mois
```

### Exercice 1.1 : de la variance à la volatilité

Un gérant dispose de la variance annuelle de 4 portefeuilles.

1. Créez `variances = [0.0100, 0.0225, 0.0400, 0.0625]`.
2. Avec `apply` et `math.sqrt`, calculez la volatilité de chaque portefeuille.
3. Avec `apply` et une `lambda`, calculez le double de chaque volatilité (stress simplifié).

<details><summary>Correction</summary>

```python
variances = [0.0100, 0.0225, 0.0400, 0.0625]

# 1) racine carrée de chaque variance = volatilité
vols = apply(variances, math.sqrt)
print(vols)                               # [0.1, 0.15, 0.2, 0.25]

# 2) lambda : fonction anonyme qui double la valeur
print(apply(vols, lambda v: v * 2))       # [0.2, 0.3, 0.4, 0.5]
```

</details>

### Exercice 1.2 : annualiser des rendements mensuels

Avec `apply` et une `lambda`, annualisez chaque rendement de `rendements_mensuels` avec \((1+r)^{12}-1\), arrondi à 4 décimales.

<details><summary>Correction</summary>

```python
# Formule composée : (1 + r)^12 - 1, arrondie à 4 décimales
print(apply(rendements_mensuels, lambda r: round((1 + r) ** 12 - 1, 4)))
```

</details>

### Exercice 1.3 : map, filter et range

Soit `L = list(range(-5, 6))` (performances mensuelles en %).

1. Avec `map`, calculez le carré de chaque élément.
2. Avec `filter`, gardez les mois gagnants (valeurs positives).
3. Combinez `map` et `filter` : cube des valeurs positives et paires.

<details><summary>Correction</summary>

```python
L = list(range(-5, 6))   # de -5 à 5 inclus

# 1) carré de chaque élément (map renvoie un itérateur : on le convertit en liste)
print(list(map(lambda x: x ** 2, L)))

# 2) mois gagnants uniquement
print(list(filter(lambda x: x > 0, L)))

# 3) filter d'abord (positif et pair), puis map (cube)
print(list(map(lambda x: x ** 3, filter(lambda x: x > 0 and x % 2 == 0, L))))   # [8, 64]
```

</details>

## Module 2 : Expressions régulières (atelier 1)

**Objectif** : extraire des informations structurées de textes libres (notes de gérants, e-mails, rapports).

| Motif | Rôle |
|---|---|
| `r"[\w.]+@[\w.]+\.\w+"` | adresse e-mail |
| `r"\d{3}-\d{3}-\d{3}"` | téléphone 123-456-789 |
| `r"\b[A-Z]{2}[0-9A-Z]{9}[0-9]\b"` | code ISIN |
| `r"www\.[\w.-]+\w"` | site web |

```python
textes = [
    "Note gérant: alice.martin@exemple.fr - fonds FR0010000001 - tel: 123-456-789",
    "Desk taux: bob.durand@exemple.com - ISIN LU0010000002 - site: www.exemple-research.org",
    "Comité ESG: tel: 987-654-321 - ISIN FR0010000003 et IE0010000004",
]
```

### Exercice 2.1 : extraction dans des commentaires de gérants

Avec `apply` et `re.findall`, extrayez de la liste `textes` : 1) les e-mails, 2) les téléphones, 3) les ISIN.

<details><summary>Correction</summary>

```python
# 1) e-mails
print(apply(textes, lambda t: re.findall(r"[\w.]+@[\w.]+\.\w+", t)))
# 2) téléphones au format 123-456-789
print(apply(textes, lambda t: re.findall(r"\d{3}-\d{3}-\d{3}", t)))
# 3) codes ISIN : 2 lettres + 9 caractères alphanumériques + 1 chiffre
print(apply(textes, lambda t: re.findall(r"\b[A-Z]{2}[0-9A-Z]{9}[0-9]\b", t)))
```

</details>

## Module 3 : Charger et explorer l'univers de fonds (atelier 2)

**Objectif** : prendre en main un DataFrame. Avant toute analyse, on vérifie taille, types et valeurs manquantes.

### Exercice 3.1 : chargement et premier contrôle

1. Chargez `fonds.csv` dans `df`.
2. Affichez les 5 premières lignes, les 4 dernières, `shape` et `size`.
3. Affichez les types (`info()`) et les valeurs manquantes par colonne.

<details><summary>Correction</summary>

```python
df = pd.read_csv("fonds.csv")     # chargement du CSV
print(df.head())                  # 5 premières lignes
print(df.tail(4))                 # 4 dernières lignes
print(df.shape)                   # (40, 11)
print(df.size)                    # 440 = 40 lignes x 11 colonnes
df.info()                         # types et valeurs non nulles
print(df.isna().sum())            # esg_note : 2 valeurs manquantes
```

</details>

### Exercice 3.2 : statistiques descriptives

1. Utilisez `describe()`.
2. Quel est l'encours total de l'univers en Md EUR ?
3. Quelle est la performance moyenne à 1 an ?

<details><summary>Correction</summary>

```python
print(df.describe())                         # résumé des colonnes numériques
print(df["encours_meur"].sum() / 1000, "Md EUR")
print(round(df["perf_1a_pct"].mean(), 2), "%")
```

</details>

## Module 4 : Sélection, tri, comptages, graphiques (atelier 2)

**Rappel** : `iloc` sélectionne par position (fin exclue), `loc` par étiquette (fin incluse).

### Exercice 4.1 : colonnes et extraction

1. Affichez la liste des colonnes.
2. Extrayez `classe_actifs` et affichez ses 5 premiers éléments.
3. Récupérez la valeur de `style` pour la 6e ligne.
4. Créez `df_risque` avec `nom_fonds`, `sri`, `volatilite_pct`.

<details><summary>Correction</summary>

```python
print(df.columns.tolist())                     # liste des colonnes
print(df["classe_actifs"].head())              # une colonne = une Series
print(df["style"].iloc[5])                     # 6e ligne = position 5 (départ à 0)
df_risque = df[["nom_fonds", "sri", "volatilite_pct"]]   # double crochet = DataFrame
print(df_risque.head())
```

</details>

### Exercice 4.2 : tri et répartition

1. Affichez les 5 plus gros fonds par encours.
2. Comptez les fonds par classe d'actifs.
3. Tracez un diagramme en barres.

<details><summary>Correction</summary>

```python
print(df.sort_values("encours_meur", ascending=False).head(5))

repartition = df["classe_actifs"].value_counts()   # comptage par modalité
print(repartition)

repartition.plot(kind="bar", title="Nombre de fonds par classe d'actifs")
plt.ylabel("Nombre de fonds")
plt.tight_layout()
plt.show()
```

</details>

### Exercice 4.3 : sous-ensemble et histogramme

1. Extrayez les lignes 5 à 10 incluses.
2. Gardez `nom_fonds` et `sri` dans `subset_df`.
3. Histogramme de `sri` sur `subset_df`, puis sur tout `df`. Comparez.

<details><summary>Correction</summary>

```python
# iloc : fin exclue, donc 5:11 pour obtenir les lignes 5 à 10
subset_df = df.iloc[5:11][["nom_fonds", "sri"]]
# équivalent : df.loc[5:10, ["nom_fonds", "sri"]]  (loc : fin incluse)

subset_df["sri"].plot(kind="hist", bins=range(1, 9), title="SRI (sous-ensemble)")
plt.show()

df["sri"].plot(kind="hist", bins=range(1, 9), title="SRI (univers complet)")
plt.show()
# Discussion : un petit échantillon donne une distribution peu fiable
```

</details>

## Module 5 : Variables métier et agrégations (programme Pandas)

**Explication** : `pd.cut` découpe en tranches, un filtre booléen garde les lignes qui respectent une condition, `groupby` regroupe puis agrège.

### Exercice 5.1 : tranches d'encours

Ajoutez `taille` : Petit (< 500 M EUR), Moyen (500 à 2 000), Grand (> 2 000). Comptez les fonds par tranche.

<details><summary>Correction</summary>

```python
df["taille"] = pd.cut(
    df["encours_meur"],
    bins=[0, 500, 2000, float("inf")],      # bornes des tranches
    labels=["Petit", "Moyen", "Grand"],
)
print(df["taille"].value_counts())
```

</details>

### Exercice 5.2 : filtres métier

1. `df_actifs` : fonds de style Actif.
2. `df_surperf` : performance >= moyenne de l'univers, triés par performance décroissante.
3. `df_coeur` : encours entre le 1er et le 3e quartile.

<details><summary>Correction</summary>

```python
df_actifs = df[df["style"] == "Actif"]                       # filtre simple

df_surperf = (df[df["perf_1a_pct"] >= df["perf_1a_pct"].mean()]
                .sort_values("perf_1a_pct", ascending=False))

q1, q3 = df["encours_meur"].quantile([0.25, 0.75])           # quartiles
df_coeur = df[(df["encours_meur"] >= q1) & (df["encours_meur"] <= q3)]  # & = ET, parenthèses obligatoires
print(len(df_actifs), len(df_surperf), len(df_coeur))
```

</details>

### Exercice 5.3 : ratio de Sharpe simplifié

Taux sans risque 2 %. Calculez `sharpe = (perf_1a_pct - 2) / volatilite_pct` et affichez les 5 meilleurs fonds.

<details><summary>Correction</summary>

```python
rf = 2.0   # taux sans risque en %
df["sharpe"] = (df["perf_1a_pct"] - rf) / df["volatilite_pct"]   # opération vectorisée
cols = ["nom_fonds", "classe_actifs", "perf_1a_pct", "volatilite_pct", "sharpe"]
print(df.sort_values("sharpe", ascending=False)[cols].head(5))
# Attention : un monétaire très peu volatil peut afficher un Sharpe extrême.
# Comparer les ratios au sein d'une même classe d'actifs.
```

</details>

### Exercice 5.4 : comparer les groupes

1. Performance, volatilité et frais moyens par classe d'actifs.
2. Frais moyens : actif vs passif.
3. Encours moyen par taille (`observed=True`).

<details><summary>Correction</summary>

```python
print(df.groupby("classe_actifs")[["perf_1a_pct", "volatilite_pct", "frais_pct"]].mean().round(2))
print(df.groupby("style")["frais_pct"].mean().round(2))
# observed=True : ne garde que les catégories présentes dans les données
print(df.groupby("taille", observed=True)["encours_meur"].mean().round(0))
```

</details>

## Module 6 : Flux de collecte, dates, pivot et fusion (programme Pandas)

**Explication** : collecte nette = souscriptions - rachats. `pd.to_datetime` / `parse_dates` convertit en dates, `.dt.month` extrait le mois, `merge` joint deux tables sur une clé.

### Exercice 6.1 : préparer les flux

1. Chargez `flux.csv` dans `df_flux` avec `parse_dates=["datetime"]`.
2. Créez `montant_signe` (positif pour souscription, négatif pour rachat).
3. Créez `mois`.

<details><summary>Correction</summary>

```python
df_flux = pd.read_csv("flux.csv", parse_dates=["datetime"])
# np.where(condition, valeur_si_vrai, valeur_si_faux)
df_flux["montant_signe"] = np.where(df_flux["type"] == "Souscription",
                                    df_flux["montant_keur"], -df_flux["montant_keur"])
df_flux["mois"] = df_flux["datetime"].dt.month   # accesseur .dt pour les dates
print(df_flux.head())
```

</details>

### Exercice 6.2 : collecte nette par mois et canal

1. Collecte nette totale en M EUR.
2. Collecte par canal et par mois (`groupby`).
3. Tableau croisé (`pivot_table`), canaux en lignes, mois en colonnes.
4. Graphique de la collecte nette mensuelle.

<details><summary>Correction</summary>

```python
print(df_flux["montant_signe"].sum() / 1000, "M EUR")   # k EUR -> M EUR

collecte_canal_mois = df_flux.groupby(["canal", "mois"])["montant_signe"].sum().reset_index()

pivot = df_flux.pivot_table(index="canal", columns="mois",
                            values="montant_signe", aggfunc="sum")
print((pivot / 1000).round(1))

collecte_mois = df_flux.groupby("mois")["montant_signe"].sum().reset_index()
collecte_mois.plot(x="mois", y="montant_signe", kind="bar", legend=False,
                   title="Collecte nette mensuelle (k EUR)")
plt.show()
```

</details>

### Exercice 6.3 : part de chaque canal dans les souscriptions

Par mois, calculez la part de chaque canal dans les souscriptions brutes, avec `merge`.

<details><summary>Correction</summary>

```python
sub = df_flux[df_flux["type"] == "Souscription"]     # souscriptions brutes uniquement

par_canal = sub.groupby(["canal", "mois"])["montant_keur"].sum().reset_index()
par_mois = sub.groupby("mois")["montant_keur"].sum().reset_index()

# On rapproche le total mensuel de chaque ligne canal-mois
part = par_canal.merge(par_mois, on="mois", suffixes=("_canal", "_total"))
part["part_canal"] = part["montant_keur_canal"] / part["montant_keur_total"]
part = part.drop(columns=["montant_keur_canal", "montant_keur_total"])

print(part.pivot_table(index="canal", columns="mois", values="part_canal").round(2))
```

</details>

### Exercice 6.4 : relier flux et caractéristiques des fonds

1. Joignez `df_flux` et `df[["isin","classe_actifs","style"]]` sur `isin`.
2. Collecte nette par classe d'actifs puis par style.
3. Quelle classe collecte le plus ?

<details><summary>Correction</summary>

```python
flux_fonds = df_flux.merge(df[["isin", "classe_actifs", "style"]], on="isin", how="left")
assert len(flux_fonds) == len(df_flux)   # contrôle : le merge ne doit pas dupliquer de lignes

collecte_classe = (flux_fonds.groupby("classe_actifs")["montant_signe"].sum() / 1000).round(1)
print(collecte_classe.sort_values(ascending=False))   # collecte nette en M EUR
print((flux_fonds.groupby(["classe_actifs", "style"])["montant_signe"].sum() / 1000).round(1))
```

</details>

## Module 7 : Mini-projet, fiche de synthèse

**Contexte** : votre responsable demande une fiche de synthèse par classe d'actifs pour le comité.

**Livrable** : `synthese` avec, par classe : nombre de fonds, encours total (Md EUR), performance moyenne, volatilité moyenne, frais moyens, collecte nette (M EUR). Triez par encours, exportez en CSV, faites un graphique risque/rendement et rédigez 3 lignes de commentaire.

**Grille** : données chargées et nettoyées /4, indicateurs corrects /6, graphique lisible /4, commentaire pertinent /4, lisibilité du code /2.

### Mini-projet

Construisez `synthese`, exportez `synthese.csv` et tracez le graphique risque/rendement.

<details><summary>Correction</summary>

```python
synthese = df.groupby("classe_actifs").agg(
    nb_fonds=("isin", "count"),
    encours_mdeur=("encours_meur", lambda s: round(s.sum() / 1000, 2)),
    perf_moy_pct=("perf_1a_pct", "mean"),
    vol_moy_pct=("volatilite_pct", "mean"),
    frais_moy_pct=("frais_pct", "mean"),
).round(2)

# Alignement automatique sur l'index classe_actifs
synthese["collecte_nette_meur"] = collecte_classe
synthese = synthese.sort_values("encours_mdeur", ascending=False)
synthese.to_csv("synthese.csv")
print(synthese)

# Bulles : taille proportionnelle à l'encours
plt.scatter(synthese["vol_moy_pct"], synthese["perf_moy_pct"], s=synthese["encours_mdeur"] * 20)
for nom, ligne in synthese.iterrows():
    plt.annotate(nom, (ligne["vol_moy_pct"], ligne["perf_moy_pct"]))
plt.xlabel("Volatilité moyenne (%)")
plt.ylabel("Performance 1 an moyenne (%)")
plt.title("Risque / rendement par classe d'actifs (taille = encours)")
plt.show()
```

</details>

## Module 8 : QCM de validation

1. Que renvoie `list(filter(lambda x: x > 0, [-2, 3, 5]))` ? a) `[-2]` b) `[3, 5]` c) `[True, True]` d) une erreur
2. Quelle instruction renvoie la 6e ligne d'un DataFrame ? a) `df.iloc[6]` b) `df.iloc[5]` c) `df.loc[6]` d) `df[5]`
3. `df.iloc[5:11]` et `df.loc[5:10]` (index par défaut) : a) renvoient les mêmes lignes b) `iloc` inclut la fin c) `loc` exclut la fin d) `iloc` renvoie 5 à 11
4. Quelle fonction découpe une variable continue en tranches ? a) `pd.merge` b) `pd.cut` c) `pd.melt` d) `pd.concat`
5. `df.groupby("classe_actifs")["frais_pct"].mean()` : a) moyenne globale b) moyenne par classe c) tri par frais d) suppression des doublons
6. Intérêt de `observed=True` : a) trier b) ne garder que les catégories présentes c) accélérer d) ignorer les NaN
7. Joindre deux tables sur l'ISIN en gardant la table de gauche : a) `left.merge(right, on="isin", how="left")` b) `left + right` c) `left.join(right, on=0)` d) `left.append(right)`
8. Pourquoi comparer les Sharpe au sein d'une même classe d'actifs ? a) performance du code b) niveaux de risque et rendement très différents d'une classe à l'autre c) Sharpe n'existe que pour les actions d) pandas l'impose

**Corrigé** : 1-b, 2-b, 3-a, 4-b, 5-b, 6-b, 7-a, 8-b.

## Bonnes pratiques

- Vérifier forme, types et valeurs manquantes avant toute analyse.
- Préférer les opérations vectorisées aux boucles.
- Contrôler la taille du DataFrame après un `merge`.
- Nommer les axes et indiquer les unités sur les graphiques.
- Fixer un seed pour la reproductibilité.

## Extensions possibles

- Rendements à partir de valeurs liquidatives (`pct_change`, `rolling`).
- Matrice de corrélation et heatmap seaborn.
- Analyse par note ESG.
- Thèmes dans des notes de recherche avec `str.findall` ou du NLP.
- Prédiction des rachats avec scikit-learn.
