# Atelier 6 : Sélection de variables pour un modèle de gestion d'actifs

**Public** : gérants d'actifs, analystes, data analysts (niveau intermédiaire en Python)
**Durée** : 1 journée (environ 6 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections
**Prérequis** : Atelier 1 (pandas), Atelier 4 (outliers), Atelier 5 (préparation des données)

**Contexte fil rouge** : l'équipe data d'un gérant d'actifs européen dispose de 20 variables sur 1 500 fonds (performance, risque, frais, ESG, taille, bruit, doublons) pour prédire si un fonds aura une collecte nette positive le trimestre suivant. Toutes ne sont pas utiles : certaines sont redondantes, constantes, purement aléatoires, ou pire, contiennent des informations de l'avenir. L'objectif est de garder les variables qui apportent du signal, de façon stable et explicable.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les seuils (corrélation 0,9, nombre de variables retenues) sont pédagogiques.

## Objectifs pédagogiques

1. Expliquer pourquoi sélectionner des variables : surapprentissage, lisibilité, coût, maintenance.
2. Éliminer les variables constantes, quasi constantes et fortement corrélées (méthodes de **filtre** sans cible).
3. Classer les variables selon leur lien avec la cible : test F (`f_classif`) et information mutuelle (`mutual_info_classif`).
4. Appliquer des méthodes **wrapper** : `RFE`, `RFECV`, `SequentialFeatureSelector`.
5. Appliquer des méthodes **embedded** : régression logistique L1, importance d'une forêt aléatoire, importance par permutation.
6. Repérer et éviter la **fuite de données** (variable issue du futur) et le **biais de sélection** (sélectionner avant la validation croisée).
7. Mesurer la **stabilité** d'une sélection (bootstrap) et construire un consensus entre méthodes.
8. Comparer des stratégies avec une validation rigoureuse et justifier un choix de variables.

## Familles de méthodes

| Famille | Principe | Exemples | Avantage | Limite |
|---|---|---|---|---|
| Filtre | score de chaque variable, sans modèle | variance, corrélation, F, information mutuelle | rapide, simple | ignore les interactions |
| Wrapper | on teste des sous-ensembles avec un modèle | RFE, sélection séquentielle | tient compte du modèle | coûteux, risque de surapprentissage |
| Embedded | la sélection fait partie de l'apprentissage | L1, importance des arbres | bon compromis | dépend du modèle |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et génération des données | 15 min |
| 1 | Méthodes de filtre | 80 min |
| 2 | Méthodes wrapper | 60 min |
| 3 | Méthodes embedded | 70 min |
| 4 | Pièges : fuite de données et biais de sélection | 50 min |
| 5 | Stabilité et consensus | 40 min |
| 6 | Mini-projet : comparaison de stratégies | 50 min |
| 7 | QCM et bilan | 15 min |

## Module 0 : Mise en place

**Explication** : on simule 1 500 fonds. Le signal vient de 6 variables (`perf_1a_pct`, `perf_3a_ann_pct`, `frais_pct`, `esg_score`, `volatilite_pct`, `tracking_error_pct`). Les autres sont des doublons déguisés (`perf_1a_bps`, `volatilite_ann_pct`, `log_encours`), du bruit pur (`bruit_1` à `bruit_6`) ou des variables constantes ou quasi constantes.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (VarianceThreshold, SelectKBest, f_classif, mutual_info_classif,
                                       RFE, RFECV, SequentialFeatureSelector, SelectFromModel)
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(42)       # graine : résultats reproductibles
```

```python
n = 1500
perf_1a = rng.normal(5, 4, n)
volatilite = np.abs(rng.normal(9, 5, n))
encours = rng.lognormal(6.3, 0.9, n)

df = pd.DataFrame({
    "perf_1a_pct": perf_1a,
    "perf_3a_ann_pct": 0.5 * perf_1a + rng.normal(3, 2, n),              # liée à perf_1a
    "volatilite_pct": volatilite,
    "frais_pct": np.clip(rng.normal(1.0, 0.35, n), 0.1, None),
    "esg_score": np.clip(rng.normal(4, 1.5, n), 1, 7),                    # 7 = meilleur
    "sri": np.clip(np.round(volatilite / 3) + 1, 1, 7),                   # dérivé de la volatilité
    "encours_meur": encours,
    "anciennete_ans": rng.integers(1, 26, n).astype(float),
    "tracking_error_pct": np.abs(rng.normal(2, 1, n)),
})
# Doublons déguisés (redondance)
df["perf_1a_bps"] = df["perf_1a_pct"] * 100 + rng.normal(0, 5, n)          # même info en points de base
df["volatilite_ann_pct"] = df["volatilite_pct"] + rng.normal(0, 0.3, n)    # presque identique
df["log_encours"] = np.log(df["encours_meur"])                             # transformation monotone
# Bruit pur
for i in range(1, 7):
    df[f"bruit_{i}"] = rng.normal(0, 1, n)
# Constante et quasi constante
df["flag_ucits"] = 1
df["part_eur"] = (rng.random(n) < 0.995).astype(int)

# Cible : collecte nette positive, expliquée par 6 variables seulement
score = (0.12 * (df["perf_1a_pct"] - 5) + 0.15 * (df["perf_3a_ann_pct"] - 5.5)
         - 1.6 * (df["frais_pct"] - 1) + 0.40 * (df["esg_score"] - 4)
         - 0.08 * (df["volatilite_pct"] - 9) - 0.6 * (df["tracking_error_pct"] - 2))
y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-score))).astype(int), name="collecte_positive")

features = df.columns.tolist()
print(len(features), "variables |", "taux de collecte positive :", round(y.mean(), 3))

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.3, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)                          # échelle apprise sur le train uniquement
Xs_train = pd.DataFrame(scaler.transform(X_train), columns=features, index=X_train.index)
Xs_test = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
```

## Module 1 : Méthodes de filtre

**Explication** : on évalue les variables une à une, sans entraîner de modèle final. Deux familles : les filtres **sans cible** (variance, corrélation entre variables) et **avec cible** (lien de chaque variable avec `y`).

### Exercice 1.1 : variables constantes et quasi constantes

1. Repérez les variables à une seule valeur (`nunique() == 1`).
2. Repérez celles dont la modalité dominante dépasse 99 % des lignes.
3. Testez `VarianceThreshold(threshold=0)` sur les données brutes puis sur les données standardisées. Que constatez-vous ?

<details><summary>Correction</summary>

```python
nuniq = X_train.nunique()
print("Constantes :", nuniq[nuniq == 1].index.tolist())

part_dominante = X_train.apply(lambda s: s.value_counts(normalize=True).iloc[0])    # fréquence de la valeur la plus fréquente
quasi = part_dominante[part_dominante > 0.99].index.tolist()
print("Quasi constantes (> 99 %) :", quasi)

vt_brut = VarianceThreshold(threshold=0).fit(X_train)
print("Supprimées (brut) :", X_train.columns[~vt_brut.get_support()].tolist())

vt_std = VarianceThreshold(threshold=0.01).fit(Xs_train)
print("Supprimées (standardisé, seuil 0.01) :", Xs_train.columns[~vt_std.get_support()].tolist())
# Après standardisation, toutes les variables non constantes ont une variance de 1 : le seuil de variance
# ne distingue plus rien. VarianceThreshold s'utilise sur les données brutes, ou on applique la règle
# de la fréquence dominante pour les variables binaires.
```

</details>

### Exercice 1.2 : variables fortement corrélées

1. Calculez la matrice de corrélation (valeur absolue) et affichez-la avec `plt.imshow`.
2. Écrivez `paires_correlees(X, seuil=0.9)` qui renvoie les paires dépassant le seuil.
3. Quelles paires trouvez-vous ? Lesquelles sont attendues ?

<details><summary>Correction</summary>

```python
corr = X_train.drop(columns=["flag_ucits"]).corr().abs()      # flag_ucits constante : corrélation non définie

plt.figure(figsize=(8, 7))
plt.imshow(corr, cmap="viridis")
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.colorbar(label="|corrélation|")
plt.title("Matrice de corrélation")
plt.tight_layout()
plt.show()

def paires_correlees(X, seuil=0.9):
    """Renvoie les paires de variables dont |corrélation| dépasse le seuil."""
    c = X.corr().abs()
    lignes = []
    for i, a in enumerate(c.columns):
        for b in c.columns[i + 1:]:                           # triangle supérieur : chaque paire une seule fois
            if c.loc[a, b] > seuil:
                lignes.append((a, b, round(c.loc[a, b], 3)))
    return pd.DataFrame(lignes, columns=["var_a", "var_b", "corr"]).sort_values("corr", ascending=False)

print(paires_correlees(X_train.drop(columns=["flag_ucits"])))
# Attendu : perf_1a_pct / perf_1a_bps, volatilite_pct / volatilite_ann_pct (doublons créés).
# Aussi sri / volatilite_pct, car le SRI est construit à partir de la volatilité.
```

</details>

### Exercice 1.3 : supprimer les variables redondantes

Écrivez `supprimer_correlees(X, seuil=0.9)` qui, pour chaque paire corrélée, supprime la seconde variable (selon l'ordre des colonnes). Appliquez-la sur le train. Pourquoi l'ordre des colonnes compte-t-il ? Comment choisir quelle variable garder ?

<details><summary>Correction</summary>

```python
def supprimer_correlees(X, seuil=0.9):
    """Renvoie la liste des colonnes à supprimer (la seconde de chaque paire corrélée)."""
    c = X.corr().abs()
    haut = c.where(np.triu(np.ones(c.shape), k=1).astype(bool))      # triangle supérieur sans la diagonale
    return [col for col in haut.columns if (haut[col] > seuil).any()]

sans_constantes = [f for f in features if f not in ["flag_ucits", "part_eur"]]
a_supprimer = supprimer_correlees(X_train[sans_constantes])
print("À supprimer :", a_supprimer)

features_propres = [f for f in sans_constantes if f not in a_supprimer]
print(len(features), "->", len(features_propres), "variables")
# L'ordre compte : on garde la première de la paire. Pour choisir, privilégier la variable la plus
# interprétable (perf_1a_pct plutôt que perf_1a_bps), la moins coûteuse à obtenir, ou la plus liée à la cible.
```

</details>

### Exercice 1.4 : classer les variables selon la cible

1. Avec `SelectKBest(f_classif)`, calculez le score F de chaque variable (données standardisées du train).
2. Avec `mutual_info_classif` (graine fixée), calculez l'information mutuelle.
3. Affichez un tableau trié et tracez les scores.
4. Où se situent les variables de bruit ?

<details><summary>Correction</summary>

```python
f_scores, f_pvalues = f_classif(Xs_train[features_propres], y_train)           # test F : lien linéaire avec la cible
mi_scores = mutual_info_classif(Xs_train[features_propres], y_train, random_state=42)   # lien quelconque (non linéaire)

scores = pd.DataFrame({"F": f_scores, "p_value": f_pvalues, "info_mutuelle": mi_scores},
                      index=features_propres).sort_values("F", ascending=False)
print(scores.round(4))

scores["F"].plot(kind="barh", title="Score F par variable").invert_yaxis()
plt.tight_layout()
plt.show()
# Les 6 variables de signal remontent en tête avec des p-values très faibles.
# Les variables bruit_x ont des scores faibles. Avec 6 variables de bruit, une p-value autour de 0,02 peut
# apparaître par hasard : d'où l'intérêt de la correction pour tests multiples et du consensus.
# L'information mutuelle est plus bruitée que le test F sur de petits effets : à utiliser en complément.
```

</details>

### Exercice 1.5 : choisir k

Évaluez, par validation croisée (5 plis, AUC) dans un `Pipeline`, `SelectKBest(f_classif, k)` + régression logistique pour k de 1 à 14. Tracez l'AUC selon k et choisissez un k parcimonieux.

<details><summary>Correction</summary>

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultats = []
for k in range(1, len(features_propres) + 1):
    pipe = Pipeline([("scale", StandardScaler()),
                     ("sel", SelectKBest(f_classif, k=k)),                # sélection refaite dans chaque pli
                     ("clf", LogisticRegression(max_iter=1000))])
    auc = cross_val_score(pipe, X_train[features_propres], y_train, cv=cv, scoring="roc_auc")
    resultats.append({"k": k, "auc_moyen": auc.mean(), "auc_std": auc.std()})
res_k = pd.DataFrame(resultats).set_index("k")

res_k["auc_moyen"].plot(marker="o", title="AUC en validation croisée selon k")
plt.ylabel("AUC")
plt.show()
meilleur = res_k["auc_moyen"].idxmax()
seuil = res_k.loc[meilleur, "auc_moyen"] - res_k.loc[meilleur, "auc_std"]    # règle de l'écart-type
k_parcimonieux = res_k[res_k["auc_moyen"] >= seuil].index.min()
print(f"k optimal = {meilleur} | k parcimonieux = {k_parcimonieux}")
# Au-delà de quelques variables, l'AUC plafonne : ajouter des variables n'apporte plus rien.
# On retient le plus petit k dont l'AUC reste dans l'écart-type du meilleur.
```

</details>

## Module 2 : Méthodes wrapper

**Explication** : on utilise un modèle pour évaluer des sous-ensembles de variables.
- **RFE** (*Recursive Feature Elimination*) : on entraîne, on supprime la variable la moins importante, on recommence.
- **RFECV** : RFE avec validation croisée pour choisir le nombre de variables.
- **SequentialFeatureSelector** : on ajoute (forward) ou on retire (backward) une variable à la fois selon la performance en validation croisée.

### Exercice 2.1 : RFE

Avec `RFE(LogisticRegression, n_features_to_select=6)` sur les variables propres standardisées, listez les variables retenues et le classement (`ranking_`).

<details><summary>Correction</summary>

```python
rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=6)
rfe.fit(Xs_train[features_propres], y_train)

classement = pd.DataFrame({"retenue": rfe.support_, "rang": rfe.ranking_}, index=features_propres).sort_values("rang")
print(classement)
retenues_rfe = classement.index[classement["retenue"]].tolist()
print("RFE :", retenues_rfe)
# rang 1 = retenue. Les rangs croissants indiquent l'ordre d'élimination (plus le rang est élevé, plus la variable a été éliminée tôt).
```

</details>

### Exercice 2.2 : RFECV

Utilisez `RFECV` (5 plis, AUC) pour trouver le nombre optimal de variables. Tracez l'AUC selon le nombre de variables.

<details><summary>Correction</summary>

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rfecv = RFECV(LogisticRegression(max_iter=1000), step=1, cv=cv, scoring="roc_auc", min_features_to_select=1)
rfecv.fit(Xs_train[features_propres], y_train)

print("Nombre optimal :", rfecv.n_features_)
print("Variables :", Xs_train[features_propres].columns[rfecv.support_].tolist())

scores_cv = rfecv.cv_results_["mean_test_score"]
plt.plot(range(1, len(scores_cv) + 1), scores_cv, marker="o")
plt.xlabel("Nombre de variables")
plt.ylabel("AUC (validation croisée)")
plt.title("RFECV")
plt.show()
# RFECV renvoie le maximum de la courbe, qui peut être légèrement trop généreux : appliquer ensuite la règle de parcimonie.
```

</details>

### Exercice 2.3 : sélection séquentielle

Avec `SequentialFeatureSelector` (forward, 6 variables, 3 plis, AUC), sélectionnez les variables. Comparez avec le RFE.

<details><summary>Correction</summary>

```python
sfs = SequentialFeatureSelector(LogisticRegression(max_iter=1000), n_features_to_select=6,
                                direction="forward", scoring="roc_auc", cv=3)
sfs.fit(Xs_train[features_propres], y_train)

retenues_sfs = Xs_train[features_propres].columns[sfs.get_support()].tolist()
print("SFS forward :", retenues_sfs)
print("Communes avec RFE :", sorted(set(retenues_sfs) & set(retenues_rfe)))
# Le SFS est plus coûteux : à chaque étape il entraîne un modèle par variable candidate et par pli.
# Il est adapté à un nombre de variables modéré.
```

</details>

## Module 3 : Méthodes embedded

**Explication** : le modèle sélectionne pendant l'apprentissage. La régression **L1 (Lasso)** met à zéro les coefficients des variables peu utiles. Les arbres fournissent une **importance** par variable. L'importance **par permutation** mesure la baisse de performance quand on mélange une variable sur le test : elle est moins biaisée que l'importance des arbres.

### Exercice 3.1 : régression logistique L1

1. Entraînez une régression logistique L1 (`penalty="l1"`, `solver="liblinear"`, `C=0.1`) sur les variables propres.
2. Affichez les coefficients. Combien sont nuls ?
3. Utilisez `SelectFromModel` pour récupérer les variables retenues.

<details><summary>Correction</summary>

```python
l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.1)     # C petit = pénalité forte
l1.fit(Xs_train[features_propres], y_train)

coefs = pd.Series(l1.coef_[0], index=features_propres).sort_values(key=np.abs, ascending=False)
print(coefs.round(3))
print("Coefficients nuls :", int((coefs == 0).sum()), "sur", len(coefs))

sel_l1 = SelectFromModel(l1, prefit=True)
retenues_l1 = Xs_train[features_propres].columns[sel_l1.get_support()].tolist()
print("L1 :", retenues_l1)
# Variables standardisées : les coefficients sont comparables entre eux.
# Le signe est interprétable : frais négatif, ESG et performance positifs.
```

</details>

### Exercice 3.2 : importance d'une forêt aléatoire

Entraînez un `RandomForestClassifier(n_estimators=200, random_state=42, min_samples_leaf=5)`, affichez les importances et tracez-les. Les variables de bruit ont-elles une importance nulle ?

<details><summary>Correction</summary>

```python
rf = RandomForestClassifier(n_estimators=200, random_state=42, min_samples_leaf=5, n_jobs=-1)
rf.fit(X_train[features_propres], y_train)                # les arbres n'ont pas besoin de standardisation

imp_rf = pd.Series(rf.feature_importances_, index=features_propres).sort_values(ascending=False)
print(imp_rf.round(4))
imp_rf.plot(kind="barh", title="Importance (impureté) - forêt aléatoire").invert_yaxis()
plt.tight_layout()
plt.show()
# Les variables de bruit gardent une importance non nulle : les arbres trouvent des coupures utiles par hasard,
# surtout sur les variables continues. L'importance d'impureté est donc biaisée.
```

</details>

### Exercice 3.3 : importance par permutation

Calculez l'importance par permutation de la forêt sur le **test** (10 répétitions, AUC). Comparez avec l'importance d'impureté.

<details><summary>Correction</summary>

```python
perm = permutation_importance(rf, X_test[features_propres], y_test, n_repeats=10,
                              random_state=42, scoring="roc_auc", n_jobs=-1)
imp_perm = pd.DataFrame({"moyenne": perm.importances_mean, "ecart_type": perm.importances_std},
                        index=features_propres).sort_values("moyenne", ascending=False)
print(imp_perm.round(4))

imp_perm["moyenne"].plot(kind="barh", xerr=imp_perm["ecart_type"], title="Importance par permutation (test)").invert_yaxis()
plt.tight_layout()
plt.show()
# Les variables de bruit ont une importance proche de 0 (parfois légèrement négative), contrairement à l'impureté.
# Règle simple : une variable dont la moyenne est inférieure à 2 écarts-types est considérée comme non significative.
```

</details>

### Exercice 3.4 : sélection par importance (forêt)

Utilisez `SelectFromModel(RandomForestClassifier(...), threshold="median")` pour garder la moitié des variables les plus importantes. Quelles variables sont retenues ?

<details><summary>Correction</summary>

```python
sel_rf = SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=42, min_samples_leaf=5, n_jobs=-1),
                         threshold="median")             # garde les variables au-dessus de la médiane des importances
sel_rf.fit(X_train[features_propres], y_train)
retenues_rf = np.array(features_propres)[sel_rf.get_support()].tolist()
print("Forêt :", retenues_rf)
```

</details>

## Module 4 : Pièges

### Fuite de données (*data leakage*)
Une variable calculée après la cible (par exemple le flux réel du trimestre suivant) donne un score excellent en entraînement mais n'existe pas au moment de la prédiction.

### Biais de sélection
Sélectionner les variables sur **toutes** les données avant la validation croisée donne un score optimiste, car le test a « vu » la sélection.

### Exercice 4.1 : détecter une variable issue du futur

1. Ajoutez à `df` la colonne `flux_trimestre_suivant_meur` (positive si collecte positive, négative sinon, avec du bruit).
2. Recalculez les scores F sur toutes les variables propres + cette colonne. Que constatez-vous ?
3. Comparez l'AUC avec et sans cette variable. Que décidez-vous ?

<details><summary>Correction</summary>

```python
df_fuite = df.copy()
df_fuite["flux_trimestre_suivant_meur"] = np.where(y == 1, 1, -1) * np.abs(rng.normal(40, 20, n)) + rng.normal(0, 10, n)

Xf = df_fuite.loc[X_train.index, features_propres + ["flux_trimestre_suivant_meur"]]
f, p = f_classif(StandardScaler().fit_transform(Xf), y_train)
print(pd.Series(f, index=Xf.columns).sort_values(ascending=False).head(3).round(1))   # la variable "du futur" écrase toutes les autres

def auc_cv(X, y):
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    return cross_val_score(pipe, X, y, cv=5, scoring="roc_auc").mean()

print("AUC sans fuite :", round(auc_cv(X_train[features_propres], y_train), 3))
print("AUC avec fuite :", round(auc_cv(Xf, y_train), 3))
# Un score quasi parfait doit alerter. Question à poser pour chaque variable :
# "Cette information est-elle disponible à la date où la prédiction sera utilisée ?" Sinon, on l'exclut.
```

</details>

### Exercice 4.2 : biais de sélection sur du bruit pur

Générez 100 lignes et 500 variables de bruit, avec une cible aléatoire.

1. Sélectionnez les 10 meilleures variables (`SelectKBest`) sur toutes les données, puis évaluez par validation croisée.
2. Refaites la sélection **dans** un `Pipeline` à chaque pli.
3. Comparez les deux accuracy. Que vaut-elle théoriquement ?

<details><summary>Correction</summary>

```python
Xb = rng.normal(size=(100, 500))
yb = rng.integers(0, 2, 100)                          # cible aléatoire : aucune variable n'est utile

# Erreur : la sélection a vu toutes les lignes, y compris celles des plis de validation
sel = SelectKBest(f_classif, k=10).fit(Xb, yb)
acc_biais = cross_val_score(LogisticRegression(max_iter=1000), sel.transform(Xb), yb, cv=5).mean()

# Correct : la sélection est refaite à l'intérieur de chaque pli
pipe = Pipeline([("sel", SelectKBest(f_classif, k=10)), ("clf", LogisticRegression(max_iter=1000))])
acc_ok = cross_val_score(pipe, Xb, yb, cv=5).mean()

print(f"Sélection hors validation : {acc_biais:.3f}")
print(f"Sélection dans le pipeline : {acc_ok:.3f}   (valeur théorique : environ 0.5)")
# Sur du pur bruit, la première approche affiche un score nettement supérieur à 0,5 : illusion.
# Règle : tout ce qui apprend (sélection, imputation, standardisation) va dans le Pipeline.
```

</details>

## Module 5 : Stabilité et consensus

**Explication** : une bonne sélection ne change pas quand les données changent légèrement. On refait la sélection sur des échantillons *bootstrap* et on compte la fréquence de sélection de chaque variable. On peut aussi croiser plusieurs méthodes.

### Exercice 5.1 : stabilité par bootstrap

Répétez 50 fois : tirage bootstrap du train, régression logistique L1, notation des variables retenues. Affichez la fréquence de sélection de chaque variable.

<details><summary>Correction</summary>

```python
n_boot = 50
compteur = pd.Series(0, index=features_propres, dtype=float)
Xp = Xs_train[features_propres].reset_index(drop=True)
yp = y_train.reset_index(drop=True)

for b in range(n_boot):
    idx = rng.integers(0, len(Xp), len(Xp))                  # tirage avec remise
    m = LogisticRegression(penalty="l1", solver="liblinear", C=0.1).fit(Xp.iloc[idx], yp.iloc[idx])
    compteur += (m.coef_[0] != 0)                            # +1 si la variable est retenue

frequences = (compteur / n_boot).sort_values(ascending=False)
print(frequences.round(2))
frequences.plot(kind="barh", title="Fréquence de sélection (bootstrap)").invert_yaxis()
plt.axvline(0.8, color="red", linestyle="--")
plt.tight_layout()
plt.show()
# Les 6 variables de signal sont retenues dans 100 % des rééchantillonnages. Les variables de bruit apparaissent
# 30 à 80 % du temps : avec C=0.1, le L1 est trop permissif (bruit_2 dépasse même 0,8).
# Un seul seuil de fréquence ne suffit donc pas : on le croise avec d'autres méthodes (exercice suivant).
```

</details>

### Exercice 5.2 : tableau de consensus

Construisez un tableau avec, pour chaque variable propre, un indicateur (0/1) de sélection par chaque méthode : `SelectKBest` (k=6), RFE, SFS, L1, forêt. Ajoutez le total et triez. Quelles variables retenez-vous ?

<details><summary>Correction</summary>

```python
kbest = SelectKBest(f_classif, k=6).fit(Xs_train[features_propres], y_train)
retenues_kbest = np.array(features_propres)[kbest.get_support()].tolist()

methodes = {"KBest": retenues_kbest, "RFE": retenues_rfe, "SFS": retenues_sfs,
            "L1": retenues_l1, "Foret": retenues_rf}
consensus = pd.DataFrame({nom: [int(v in lst) for v in features_propres] for nom, lst in methodes.items()},
                         index=features_propres)
consensus["total"] = consensus.sum(axis=1)
consensus["stabilite_boot"] = frequences.reindex(features_propres).round(2)
consensus = consensus.sort_values(["total", "stabilite_boot"], ascending=False)
print(consensus)

finales = consensus.index[consensus["total"] >= 3].tolist()           # retenue par au moins 3 méthodes sur 5
print("Variables retenues par consensus :", finales)
# Le consensus réduit la dépendance à une méthode. Une variable retenue par une seule méthode est suspecte.
```

</details>

## Module 6 : Mini-projet, comparer des stratégies de sélection

**Contexte** : le comité modèle demande de justifier le jeu de variables du modèle de prévision de collecte.

**Livrable** :

1. Comparer **6 stratégies** dans des `Pipeline` (standardisation + sélection + régression logistique) : toutes les variables, variables propres, propres + `SelectKBest(k=6)`, propres + RFE(6), propres + L1, propres + forêt (médiane).
2. Mesurer l'AUC en validation croisée (5 plis) **sur le train**, puis l'AUC **sur le test**, ainsi que le nombre de variables retenues.
3. Exporter le tableau (`selection_variables.csv`) et la liste finale retenue.
4. Rédiger 3 lignes de recommandation (performance, parcimonie, interprétabilité).

**Grille** : pipelines corrects, sans fuite /6, tableau comparatif /4, stabilité ou consensus /3, justification métier /4, lisibilité /3.

### Mini-projet

Réalisez la comparaison et la recommandation.

<details><summary>Correction</summary>

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr = lambda: LogisticRegression(max_iter=1000)

strategies = {
    "1_toutes": (features, [("sel", "passthrough")]),
    "2_propres": (features_propres, [("sel", "passthrough")]),
    "3_propres+KBest6": (features_propres, [("sel", SelectKBest(f_classif, k=6))]),
    "4_propres+RFE6": (features_propres, [("sel", RFE(lr(), n_features_to_select=6))]),
    "5_propres+L1": (features_propres, [("sel", SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1)))]),
    "6_propres+Foret": (features_propres, [("sel", SelectFromModel(
        RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1), threshold="median"))]),
}

lignes, retenues_par_strategie = [], {}
for nom, (cols, etapes) in strategies.items():
    pipe = Pipeline([("scale", StandardScaler())] + etapes + [("clf", lr())])
    auc_cv_train = cross_val_score(pipe, X_train[cols], y_train, cv=cv, scoring="roc_auc")   # sélection refaite dans chaque pli
    pipe.fit(X_train[cols], y_train)
    auc_test = roc_auc_score(y_test, pipe.predict_proba(X_test[cols])[:, 1])
    sel = pipe.named_steps["sel"]
    masque = sel.get_support() if hasattr(sel, "get_support") else np.ones(len(cols), dtype=bool)
    retenues_par_strategie[nom] = np.array(cols)[masque].tolist()
    lignes.append({"strategie": nom, "nb_variables": int(masque.sum()),
                   "auc_cv_moyen": auc_cv_train.mean(), "auc_cv_std": auc_cv_train.std(), "auc_test": auc_test})

tableau = pd.DataFrame(lignes).set_index("strategie").round(3)
print(tableau)
tableau.to_csv("selection_variables.csv")

for nom in ["5_propres+L1", "6_propres+Foret"]:
    print(nom, "->", retenues_par_strategie[nom])

tableau["auc_cv_moyen"].plot(kind="bar", yerr=tableau["auc_cv_std"], title="AUC en validation croisée par stratégie")
plt.ylim(0.5, 1)
plt.tight_layout()
plt.show()
# Recommandation : les AUC sont quasiment identiques (0,77 à 0,78, écarts très inférieurs à l'écart-type de 0,03)
# mais le nombre de variables varie de 6 à 20. On retient la stratégie la plus parcimonieuse (KBest ou RFE à 6 variables),
# plus lisible pour un comité et moins sensible aux changements de données. Le L1 (C=0.1) et la forêt
# conservent 2 variables de bruit : réduire C ou fixer un seuil plus strict les écarterait.
# Vérifier que chaque variable retenue est disponible à la date de prédiction (pas de variable issue du futur)
# et cohérente avec la logique métier (frais, ESG, performance).
```

</details>

## Module 7 : QCM de validation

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

**Corrigé** : 1-b, 2-c, 3-b, 4-b, 5-b, 6-b, 7-b, 8-b, 9-b, 10-b.

## Bonnes pratiques

- Commencer par le nettoyage simple : constantes, quasi constantes, doublons, identifiants.
- Se méfier des scores trop parfaits : chercher la fuite de données.
- Placer la sélection dans le `Pipeline` pour qu'elle soit refaite à chaque pli.
- Préférer plusieurs méthodes et un consensus à une méthode unique.
- Mesurer la stabilité (bootstrap) avant de figer la liste.
- À performance proche, choisir le modèle le plus parcimonieux et le plus explicable.
- Documenter la justification métier de chaque variable retenue ou exclue.

## Extensions possibles

- Importance SHAP pour expliquer les contributions individuelles.
- `ElasticNet` (L1 + L2) quand les variables sont corrélées.
- Sélection stable (*stability selection*) avec plusieurs valeurs de `C`.
- Réduction de dimension (ACP) comme alternative à la sélection.
- Suivi de la dérive des variables retenues en production.
