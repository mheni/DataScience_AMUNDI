# Atelier 7 : Modèles de Machine Learning pour la gestion d'actifs

**Public** : gérants d'actifs, analystes, data analysts (niveau intermédiaire en Python)
**Durée** : 1 journée et demie (environ 9 h) ou 2 journées
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections
**Prérequis** : Atelier 1 (pandas), Atelier 5 (préparation des données), Atelier 6 (sélection de variables)

**Contexte fil rouge** : l'équipe data d'un gérant d'actifs européen veut (1) **prédire** si un fonds aura une collecte nette positive le trimestre suivant (classification), (2) **estimer le montant** de cette collecte (régression), (3) **segmenter** les fonds en profils homogènes (clustering). Vous allez construire, comparer, régler, interpréter et sauvegarder ces modèles.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les modèles sont pédagogiques : un modèle réel exigerait des données historiques datées, une validation temporelle et une revue de conformité.

## Objectifs pédagogiques

1. Poser un problème de ML : cible, variables, découpage train/test, métrique adaptée.
2. Construire une **baseline** et la battre : régression logistique, KNN, arbre, forêt aléatoire, gradient boosting.
3. Lire et choisir les métriques de classification : accuracy, précision, rappel, F1, AUC, matrice de confusion, seuil de décision.
4. Diagnostiquer le **surapprentissage** (courbe de validation, courbe d'apprentissage).
5. Comparer des modèles par **validation croisée** dans des `Pipeline` sans fuite de données.
6. Régler les hyperparamètres (`GridSearchCV`, `RandomizedSearchCV`).
7. Construire un modèle de **régression** (Ridge, forêt, boosting) et lire MAE, RMSE, R².
8. Faire du **clustering** (KMeans, silhouette, ACP) et profiler les segments.
9. Interpréter un modèle (importance par permutation, dépendance partielle) et le **sauvegarder** (`joblib`).
10. Choisir un seuil de décision selon un critère **métier** (coût d'un faux positif).

## Panorama des modèles

| Modèle | Type | Forces | Limites | Standardisation |
|---|---|---|---|---|
| Régression logistique | classification | rapide, coefficients lisibles | relations linéaires | oui |
| KNN | classification/régression | simple, non paramétrique | sensible à l'échelle, lent | oui |
| Arbre de décision | les deux | règles lisibles | surapprend facilement | non |
| Forêt aléatoire | les deux | robuste, peu de réglages | moins lisible | non |
| Gradient boosting | les deux | souvent le plus précis | réglages plus fins | non |
| Ridge | régression | stable avec variables corrélées | linéaire | oui |
| KMeans | clustering | segments simples | nombre de clusters à fixer | oui |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et données | 20 min |
| 1 | Baseline, régression logistique, métriques, seuil | 90 min |
| 2 | Arbres, forêts, boosting, surapprentissage | 90 min |
| 3 | Comparer les modèles par validation croisée | 60 min |
| 4 | Réglage des hyperparamètres | 60 min |
| 5 | Régression : estimer le montant de collecte | 70 min |
| 6 | Clustering : segmenter les fonds | 60 min |
| 7 | Interprétation et sauvegarde | 50 min |
| 8 | Mini-projet : modèle de ciblage avec critère métier | 60 min |
| 9 | QCM et bilan | 15 min |

## Module 0 : Mise en place

**Explication** : on simule 1 500 fonds avec des relations surtout linéaires, auxquelles s'ajoutent des effets **non linéaires** (un bonus de collecte pour les notes ESG élevées, une pénalité de frais plus forte pour les fonds passifs) et beaucoup de bruit. Cela permet de tester honnêtement si les modèles à base d'arbres apportent un gain par rapport à un modèle linéaire : le gain dépend de la force de ces effets face au bruit. La cible de régression est `flux_net_meur`, celle de classification `collecte_positive` (flux strictement positif).

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold, cross_validate, cross_val_predict,
                                     validation_curve, learning_curve, GridSearchCV, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report, RocCurveDisplay, precision_recall_curve,
                             mean_absolute_error, mean_squared_error, r2_score, silhouette_score)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance, partial_dependence

rng = np.random.default_rng(42)       # graine : résultats reproductibles
```

```python
n = 1500
passif = rng.random(n) < 0.4
perf_1a = rng.normal(5, 4, n)

df = pd.DataFrame({
    "classe_actifs": rng.choice(["Actions", "Obligations", "Diversifié", "Monétaire", "Immobilier"], n,
                                p=[0.30, 0.25, 0.20, 0.15, 0.10]),
    "style": np.where(passif, "Passif", "Actif"),
    "perf_1a_pct": perf_1a,
    "perf_3a_ann_pct": 0.5 * perf_1a + rng.normal(3, 2, n),
    "volatilite_pct": np.abs(rng.normal(9, 5, n)),
    "frais_pct": np.clip(rng.normal(1.0 - 0.5 * passif, 0.3), 0.05, None),      # passif moins cher
    "esg_score": np.clip(rng.normal(4, 1.5, n), 1, 7),                          # 7 = meilleur
    "tracking_error_pct": np.abs(rng.normal(2.0 - 1.2 * passif, 0.7)),
    "encours_meur": rng.lognormal(6.3, 0.9, n),
    "anciennete_ans": rng.integers(1, 26, n).astype(float),
})

# Score de collecte avec effets non linéaires (seuil ESG, pénalité de frais plus forte pour le passif)
score = (0.12 * (df["perf_1a_pct"] - 5) + 0.15 * (df["perf_3a_ann_pct"] - 5.5)
         - 1.0 * (df["frais_pct"] - 0.8) - 0.08 * (df["volatilite_pct"] - 9)
         - 0.4 * (df["tracking_error_pct"] - 1.5) + 0.25 * (df["esg_score"] - 4)
         + 0.8 * (df["esg_score"] >= 5.5) - 1.5 * passif * (df["frais_pct"] - 0.5).clip(lower=0))
df["flux_net_meur"] = 30 * score + rng.normal(0, 25, n)                         # collecte nette en M EUR
df["collecte_positive"] = (df["flux_net_meur"] > 0).astype(int)

num = ["perf_1a_pct", "perf_3a_ann_pct", "volatilite_pct", "frais_pct", "esg_score",
       "tracking_error_pct", "encours_meur", "anciennete_ans"]
cat = ["classe_actifs", "style"]
X = df[num + cat]
y = df["collecte_positive"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(X_train.shape, X_test.shape, "| part de collecte positive :", round(y.mean(), 3))

# Deux pré-traitements : standardisation + one-hot (modèles sensibles à l'échelle), ordinal sans standardisation (arbres)
prep_lin = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
prep_tree = ColumnTransformer([("num", "passthrough", num),
                               ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])
```

## Module 1 : Baseline, régression logistique et métriques

**Explication** : on commence toujours par une **baseline** (modèle trivial). Un modèle n'a de valeur que s'il la bat nettement. La régression logistique estime une probabilité, que l'on transforme en classe avec un seuil (0,5 par défaut).

**Métriques** : accuracy (part de bonnes réponses), précision (parmi les fonds annoncés « collecte positive », combien le sont vraiment), rappel (parmi les vrais « collecte positive », combien sont détectés), F1 (moyenne harmonique), AUC (capacité à classer les positifs avant les négatifs, indépendante du seuil).

### Exercice 1.1 : baseline

1. Entraînez un `DummyClassifier(strategy="prior")` et calculez accuracy et AUC sur le test.
2. Pourquoi l'accuracy seule peut-elle tromper si les classes sont déséquilibrées ?

<details><summary>Correction</summary>

```python
dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)          # prédit toujours la classe majoritaire
proba = dummy.predict_proba(X_test)[:, 1]
print("Accuracy baseline :", round(accuracy_score(y_test, dummy.predict(X_test)), 3))
print("AUC baseline      :", round(roc_auc_score(y_test, proba), 3))     # 0.5 = hasard
# Avec 90 % de fonds de classe 0, un modèle qui répond toujours 0 obtient 90 % d'accuracy sans rien apprendre.
# Ici les classes sont assez équilibrées, mais on regarde toujours précision, rappel et AUC.
```

</details>

### Exercice 1.2 : régression logistique

1. Construisez un `Pipeline` (pré-traitement `prep_lin` + `LogisticRegression`) et entraînez-le.
2. Calculez accuracy, précision, rappel, F1 et AUC sur le test.
3. Affichez la matrice de confusion et le rapport de classification.

<details><summary>Correction</summary>

```python
logit = Pipeline([("prep", prep_lin), ("clf", LogisticRegression(max_iter=1000))])
logit.fit(X_train, y_train)

pred = logit.predict(X_test)
proba = logit.predict_proba(X_test)[:, 1]               # probabilité de collecte positive

print(f"Accuracy {accuracy_score(y_test, pred):.3f} | précision {precision_score(y_test, pred):.3f} | "
      f"rappel {recall_score(y_test, pred):.3f} | F1 {f1_score(y_test, pred):.3f} | AUC {roc_auc_score(y_test, proba):.3f}")

print(confusion_matrix(y_test, pred))                    # lignes = réel, colonnes = prédit : [[VN, FP], [FN, VP]]
print(classification_report(y_test, pred, target_names=["collecte <= 0", "collecte > 0"]))
```

</details>

### Exercice 1.3 : courbe ROC et seuil de décision

1. Tracez la courbe ROC de la régression logistique.
2. Calculez précision et rappel pour les seuils 0,3 / 0,5 / 0,7.
3. Quel seuil choisir si on veut éviter de rater des fonds à collecte positive ? Et si on veut éviter les fausses alertes ?

<details><summary>Correction</summary>

```python
RocCurveDisplay.from_predictions(y_test, proba, name="Régression logistique")
plt.plot([0, 1], [0, 1], "k--", label="Hasard")
plt.legend()
plt.title("Courbe ROC")
plt.show()

lignes = []
for seuil in [0.3, 0.5, 0.7]:
    p = (proba >= seuil).astype(int)                       # classe 1 si la probabilité dépasse le seuil
    lignes.append({"seuil": seuil, "precision": precision_score(y_test, p),
                   "rappel": recall_score(y_test, p), "nb_alertes": int(p.sum())})
print(pd.DataFrame(lignes).round(3))
# Seuil bas : on détecte presque tous les positifs (rappel élevé) mais avec plus de fausses alertes (précision plus faible).
# Seuil haut : peu d'alertes, mais plus fiables. Le bon seuil dépend du coût de chaque erreur (module 8).
```

</details>

### Exercice 1.4 : lire les coefficients

Affichez les coefficients de la régression logistique avec les noms de variables, triés par valeur absolue. Quelles variables poussent la probabilité à la hausse ou à la baisse ?

<details><summary>Correction</summary>

```python
noms = logit.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(logit.named_steps["clf"].coef_[0], index=noms).sort_values(key=np.abs, ascending=False)
print(coefs.round(3).head(10))
# Variables numériques standardisées : coefficients comparables. Positif = hausse de probabilité (ESG, performance),
# négatif = baisse (frais, volatilité, tracking error). Un modèle linéaire ne représente ni le seuil ESG ni l'interaction
# frais x passif : les arbres pourront les capter, à condition que l'effet soit assez fort face au bruit.
```

</details>

## Module 2 : Arbres, forêts, boosting et surapprentissage

**Explication**
- **Arbre** : suite de règles « si... alors ». Profond, il mémorise le train (*surapprentissage*).
- **Forêt aléatoire** : moyenne de nombreux arbres entraînés sur des échantillons différents (réduit la variance).
- **Gradient boosting** : arbres construits successivement, chacun corrigeant les erreurs des précédents.

### Exercice 2.1 : un arbre lisible

1. Entraînez un arbre de profondeur 3 (`max_depth=3`) sur les données avec `prep_tree`.
2. Affichez ses règles avec `export_text`.
3. Évaluez-le sur le test (AUC).

<details><summary>Correction</summary>

```python
arbre = Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))])
arbre.fit(X_train, y_train)

noms = list(num) + list(cat)                                 # prep_tree conserve l'ordre : numériques puis catégorielles
print(export_text(arbre.named_steps["clf"], feature_names=noms))
print("AUC test :", round(roc_auc_score(y_test, arbre.predict_proba(X_test)[:, 1]), 3))
# Les premières coupures portent sur les variables les plus discriminantes (ici performance à 3 ans, frais, ESG).
# Un arbre de profondeur 3 est très lisible mais peu performant (AUC bien inférieure à la régression logistique).
```

</details>

### Exercice 2.2 : surapprentissage avec la profondeur

Avec `validation_curve` (5 plis, AUC), faites varier `max_depth` de 1 à 15. Tracez l'AUC d'entraînement et de validation. À partir de quelle profondeur le modèle surapprend-il ?

<details><summary>Correction</summary>

```python
profondeurs = np.arange(1, 16)
pipe = Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(random_state=42))])
cv = StratifiedKFold(5, shuffle=True, random_state=42)

auc_train, auc_val = validation_curve(pipe, X_train, y_train, param_name="clf__max_depth",
                                      param_range=profondeurs, cv=cv, scoring="roc_auc")
plt.plot(profondeurs, auc_train.mean(axis=1), "o-", label="entraînement")
plt.plot(profondeurs, auc_val.mean(axis=1), "o-", label="validation")
plt.xlabel("max_depth")
plt.ylabel("AUC")
plt.legend()
plt.title("Surapprentissage d'un arbre")
plt.show()

meilleure = profondeurs[auc_val.mean(axis=1).argmax()]
print("Meilleure profondeur en validation :", meilleure)
# L'AUC d'entraînement monte vers 1 alors que celui de validation plafonne puis baisse :
# l'écart grandissant est le signe du surapprentissage.
```

</details>

### Exercice 2.3 : forêt aléatoire et gradient boosting

Entraînez une `RandomForestClassifier` (200 arbres, `min_samples_leaf=5`) et un `HistGradientBoostingClassifier` sur `prep_tree`. Comparez leurs AUC test à celle de la régression logistique.

<details><summary>Correction</summary>

```python
foret = Pipeline([("prep", prep_tree),
                  ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1))])
boost = Pipeline([("prep", prep_tree),
                  ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42))])

for nom, modele in [("Régression logistique", logit), ("Forêt aléatoire", foret), ("Gradient boosting", boost)]:
    modele.fit(X_train, y_train)
    auc = roc_auc_score(y_test, modele.predict_proba(X_test)[:, 1])
    print(f"{nom:22s} AUC test = {auc:.3f}")
# Les trois AUC sont proches (environ 0,89) : ici la régression logistique n'est pas battue, car la relation
# est surtout linéaire et le bruit est important. Un modèle plus complexe n'est pas automatiquement meilleur ;
# il faut le confirmer par validation croisée (module suivant).
```

</details>

### Exercice 2.4 : courbe d'apprentissage

Avec `learning_curve`, tracez l'AUC d'entraînement et de validation de la forêt en fonction de la taille de l'échantillon. Ajouter des données améliorerait-il le modèle ?

<details><summary>Correction</summary>

```python
tailles, auc_tr, auc_va = learning_curve(foret, X_train, y_train, cv=5, scoring="roc_auc",
                                         train_sizes=np.linspace(0.25, 1.0, 4), n_jobs=-1, random_state=42)
plt.plot(tailles, auc_tr.mean(axis=1), "o-", label="entraînement")
plt.plot(tailles, auc_va.mean(axis=1), "o-", label="validation")
plt.xlabel("Taille de l'échantillon d'entraînement")
plt.ylabel("AUC")
plt.legend()
plt.title("Courbe d'apprentissage (forêt aléatoire)")
plt.show()
# Si la courbe de validation continue de monter, plus de données aideraient.
# Si elle plafonne et reste loin de l'entraînement, il faut régulariser ou changer de variables.
```

</details>

## Module 3 : Comparer les modèles par validation croisée

**Explication** : un seul découpage train/test dépend du hasard. La **validation croisée stratifiée** répète l'évaluation sur plusieurs plis et donne une moyenne et un écart-type. Le pré-traitement est dans le `Pipeline` pour éviter toute fuite de données. Le jeu de test reste **intact** jusqu'à l'évaluation finale.

### Exercice 3.1 : tableau comparatif

Comparez en validation croisée (5 plis stratifiés, scoring accuracy / F1 / AUC) : baseline, régression logistique, KNN (k=15), arbre (profondeur 4), forêt, gradient boosting. Présentez moyenne et écart-type dans un tableau trié par AUC.

<details><summary>Correction</summary>

```python
modeles = {
    "Baseline": Pipeline([("prep", prep_lin), ("clf", DummyClassifier(strategy="prior"))]),
    "Logistique": Pipeline([("prep", prep_lin), ("clf", LogisticRegression(max_iter=1000))]),
    "KNN (k=15)": Pipeline([("prep", prep_lin), ("clf", KNeighborsClassifier(n_neighbors=15))]),
    "Arbre (prof. 4)": Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=4, random_state=42))]),
    "Forêt": foret,
    "Boosting": boost,
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)

lignes = []
for nom, m in modeles.items():
    res = cross_validate(m, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)
    lignes.append({"modele": nom,
                   "accuracy": res["test_accuracy"].mean(),
                   "f1": res["test_f1"].mean(),
                   "auc": res["test_roc_auc"].mean(),
                   "auc_std": res["test_roc_auc"].std()})
comparaison = pd.DataFrame(lignes).set_index("modele").sort_values("auc", ascending=False).round(3)
print(comparaison)

comparaison["auc"].plot(kind="barh", xerr=comparaison["auc_std"], title="AUC en validation croisée").invert_yaxis()
plt.xlim(0.4, 1)
plt.tight_layout()
plt.show()
# Lire les écarts avec l'écart-type : deux modèles dont l'AUC diffère de moins d'un écart-type
# ne sont pas distinguables de façon fiable. Ici la régression logistique est en tête (environ 0,89), devant le
# boosting et la forêt (0,87 à 0,88) : à performance proche, le modèle le plus simple est préférable.
```

</details>

### Exercice 3.2 : stabilité selon le découpage

Comparez l'AUC de la forêt avec `KFold` non stratifié (sans mélange) et `StratifiedKFold` mélangé. Répétez avec 2 graines pour le second. Que constatez-vous sur la variabilité ?

<details><summary>Correction</summary>

```python
from sklearn.model_selection import cross_val_score

def auc_foret(cv):
    """AUC de la forêt en validation croisée pour une stratégie de découpage donnée."""
    return cross_val_score(foret, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

kf = auc_foret(KFold(5, shuffle=False))
print("KFold sans mélange :", kf.round(3), "| moyenne", kf.mean().round(3))

for graine in [1, 2]:
    skf = auc_foret(StratifiedKFold(5, shuffle=True, random_state=graine))
    print(f"StratifiedKFold graine {graine} :", skf.round(3), "| moyenne", skf.mean().round(3))
# La moyenne varie peu, mais chaque pli peut s'écarter de plusieurs points d'AUC : c'est pourquoi on
# rapporte moyenne et écart-type. Sans mélange, si les données sont ordonnées (par date, par classe), les plis
# ne sont pas représentatifs. Pour des séries temporelles réelles : TimeSeriesSplit, jamais de mélange.
```

</details>

## Module 4 : Réglage des hyperparamètres

**Explication** : les hyperparamètres (profondeur, nombre d'arbres, taux d'apprentissage) ne s'apprennent pas : on les choisit par validation croisée. `GridSearchCV` teste toutes les combinaisons, `RandomizedSearchCV` en tire un nombre fixé au hasard (plus rapide sur de grands espaces). Le réglage se fait sur le **train**, le test n'est utilisé qu'une fois à la fin.

### Exercice 4.1 : GridSearchCV sur le gradient boosting

Cherchez les meilleurs `learning_rate` (0,03 / 0,1), `max_depth` (2 / 3 / 4) et `max_iter` (100 / 200) avec 3 plis, scoring AUC. Affichez les meilleurs paramètres, l'AUC de validation et l'AUC sur le test.

<details><summary>Correction</summary>

```python
grille = {
    "clf__learning_rate": [0.03, 0.1],
    "clf__max_depth": [2, 3, 4],
    "clf__max_iter": [100, 200],
}
recherche = GridSearchCV(boost, grille, cv=3, scoring="roc_auc", n_jobs=-1)
recherche.fit(X_train, y_train)

print("Meilleurs paramètres :", recherche.best_params_)
print("AUC validation (CV) :", round(recherche.best_score_, 3))
print("AUC test            :", round(roc_auc_score(y_test, recherche.predict_proba(X_test)[:, 1]), 3))

resultats = pd.DataFrame(recherche.cv_results_)[["params", "mean_test_score", "std_test_score"]]
print(resultats.sort_values("mean_test_score", ascending=False).head(5).round(3))
# 2 x 3 x 2 = 12 combinaisons x 3 plis = 36 entraînements. Le coût croît très vite avec le nombre de paramètres.
# Le meilleur modèle est peu profond (max_depth=2) : la structure est plutôt additive, donc peu d'interactions à capter.
```

</details>

### Exercice 4.2 : RandomizedSearchCV sur la forêt

Avec `RandomizedSearchCV` (10 tirages, 3 plis, AUC), cherchez `n_estimators` (100 à 300), `max_depth` (4 à 12 ou `None`), `min_samples_leaf` (1 à 15) et `max_features` (`sqrt`, `0.5`). Comparez avec les paramètres par défaut.

<details><summary>Correction</summary>

```python
distributions = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [4, 6, 8, 12, None],
    "clf__min_samples_leaf": [1, 3, 5, 10, 15],
    "clf__max_features": ["sqrt", 0.5],
}
alea = RandomizedSearchCV(foret, distributions, n_iter=10, cv=3, scoring="roc_auc",
                          random_state=42, n_jobs=-1)
alea.fit(X_train, y_train)
print("Meilleurs paramètres :", alea.best_params_)
print("AUC validation :", round(alea.best_score_, 3))

defaut = Pipeline([("prep", prep_tree), ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))])
defaut.fit(X_train, y_train)
print("AUC test (réglé)  :", round(roc_auc_score(y_test, alea.predict_proba(X_test)[:, 1]), 3))
print("AUC test (défaut) :", round(roc_auc_score(y_test, defaut.predict_proba(X_test)[:, 1]), 3))
# Le gain du réglage est souvent modeste par rapport au choix des variables et de la famille de modèle.
```

</details>

## Module 5 : Régression, estimer le montant de collecte

**Explication** : on prédit maintenant `flux_net_meur`, une variable continue. Métriques : **MAE** (erreur absolue moyenne, en M€), **RMSE** (pénalise les grosses erreurs), **R²** (part de variance expliquée : 1 = parfait, 0 = pas mieux que la moyenne).

### Exercice 5.1 : baseline et modèles de régression

1. Découpez les données (la cible est `flux_net_meur`, sans `collecte_positive`).
2. Entraînez : baseline (moyenne), `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`.
3. Comparez MAE, RMSE et R² sur le test.

<details><summary>Correction</summary>

```python
yr = df["flux_net_meur"]
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, yr, test_size=0.25, random_state=42)

modeles_reg = {
    "Baseline (moyenne)": Pipeline([("prep", prep_lin), ("reg", DummyRegressor(strategy="mean"))]),
    "Ridge": Pipeline([("prep", prep_lin), ("reg", Ridge(alpha=1.0))]),
    "Forêt": Pipeline([("prep", prep_tree),
                       ("reg", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1))]),
    "Boosting": Pipeline([("prep", prep_tree),
                          ("reg", HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42))]),
}
lignes, predictions = [], {}
for nom, m in modeles_reg.items():
    m.fit(Xr_train, yr_train)
    p = m.predict(Xr_test)
    predictions[nom] = p
    lignes.append({"modele": nom, "MAE": mean_absolute_error(yr_test, p),
                   "RMSE": np.sqrt(mean_squared_error(yr_test, p)), "R2": r2_score(yr_test, p)})
print(pd.DataFrame(lignes).set_index("modele").round(3))
# R2 de la baseline proche de 0 par construction. Ridge fait mieux que la forêt et le boosting (R2 d'environ 0,68),
# car la relation est surtout linéaire. Le bruit simulé (écart-type 25) limite le R2 maximal atteignable.
```

</details>

### Exercice 5.2 : résidus

Pour le meilleur modèle, tracez les valeurs prédites contre les valeurs réelles et l'histogramme des résidus. Les erreurs sont-elles centrées et sans structure ?

<details><summary>Correction</summary>

```python
meilleur_nom = min(lignes, key=lambda l: l["RMSE"])["modele"]
p = predictions[meilleur_nom]
residus = yr_test - p

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(yr_test, p, s=8, alpha=0.5)
lim = [yr_test.min(), yr_test.max()]
axes[0].plot(lim, lim, "r--")                               # prédiction parfaite
axes[0].set_xlabel("Réel (M EUR)")
axes[0].set_ylabel("Prédit (M EUR)")
axes[0].set_title(f"{meilleur_nom} : prédit vs réel")
axes[1].hist(residus, bins=40)
axes[1].set_title("Résidus")
plt.tight_layout()
plt.show()
print(f"Moyenne des résidus : {residus.mean():.2f} | écart-type : {residus.std():.2f}")
# Des résidus centrés autour de 0 et sans structure sont bon signe. Une forme en entonnoir ou en courbe
# signalerait une variance non constante ou une relation manquée.
```

</details>

## Module 6 : Clustering, segmenter les fonds

**Explication** : le clustering est **non supervisé** : pas de cible. **KMeans** regroupe les fonds proches dans l'espace des variables standardisées. On choisit le nombre de clusters avec la **silhouette** (entre -1 et 1, plus c'est haut mieux c'est) et on interprète les segments avec le métier.

### Exercice 6.1 : choisir le nombre de clusters

1. Standardisez `perf_1a_pct`, `volatilite_pct`, `frais_pct`, `esg_score`, `tracking_error_pct`.
2. Pour k de 2 à 8, calculez l'inertie et le score de silhouette.
3. Tracez les deux courbes et choisissez k.

<details><summary>Correction</summary>

```python
vars_cluster = ["perf_1a_pct", "volatilite_pct", "frais_pct", "esg_score", "tracking_error_pct"]
Z = StandardScaler().fit_transform(df[vars_cluster])       # KMeans est sensible à l'échelle

lignes = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    lignes.append({"k": k, "inertie": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
res_k = pd.DataFrame(lignes).set_index("k")
print(res_k.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
res_k["inertie"].plot(marker="o", ax=axes[0], title="Inertie (méthode du coude)")
res_k["silhouette"].plot(marker="o", ax=axes[1], title="Silhouette")
plt.tight_layout()
plt.show()
k_choisi = int(res_k["silhouette"].idxmax())
print("k retenu (silhouette max) :", k_choisi)
# La silhouette reste faible (moins de 0,2) : les données n'ont pas de groupes nets. Elle est maximale à k=2, qui sépare
# surtout gestion active et passive. Un k plus grand n'est utile que s'il produit des segments interprétables.
```

</details>

### Exercice 6.2 : profiler les segments

1. Entraînez KMeans avec `k_choisi` et ajoutez `segment` à `df`.
2. Calculez la moyenne des variables et le taux de collecte positive par segment.
3. Donnez un nom métier à chaque segment.

<details><summary>Correction</summary>

```python
km = KMeans(n_clusters=k_choisi, n_init=10, random_state=42).fit(Z)
df["segment"] = km.labels_

profil = df.groupby("segment").agg(
    nb_fonds=("segment", "size"),
    perf_1a=("perf_1a_pct", "mean"), volatilite=("volatilite_pct", "mean"),
    frais=("frais_pct", "mean"), esg=("esg_score", "mean"), tracking_error=("tracking_error_pct", "mean"),
    taux_collecte_positive=("collecte_positive", "mean"),
).round(2)
print(profil)
print(pd.crosstab(df["segment"], df["style"], normalize="index").round(2))
# Segment 0 : gestion active chère (frais d'environ 1,04 %, tracking error d'environ 2,1), 94 % d'actifs, collecte positive dans 38 % des cas.
# Segment 1 : passif à bas coût (frais d'environ 0,5 %, tracking error d'environ 0,9), collecte positive dans 65 % des cas.
# Le nom doit raconter un profil compréhensible par un gérant.
```

</details>

### Exercice 6.3 : visualiser avec une ACP

Projetez `Z` en 2 dimensions avec `PCA`, colorez par segment et affichez la part de variance expliquée.

<details><summary>Correction</summary>

```python
pca = PCA(n_components=2, random_state=42)
Z2 = pca.fit_transform(Z)
print("Variance expliquée :", pca.explained_variance_ratio_.round(3), "| cumulée :", pca.explained_variance_ratio_.sum().round(3))

plt.scatter(Z2[:, 0], Z2[:, 1], c=df["segment"], s=8, cmap="tab10", alpha=0.7)
plt.xlabel("Composante 1")
plt.ylabel("Composante 2")
plt.title("Segments de fonds (projection ACP)")
plt.show()
# Les 2 axes ne résument qu'une partie de l'information : un chevauchement visuel ne prouve pas
# que les segments sont mal séparés dans l'espace d'origine.
```

</details>

## Module 7 : Interprétation et sauvegarde

**Explication** : un comité exige de comprendre pourquoi un modèle prédit. On utilise l'**importance par permutation** (baisse de performance quand on mélange une variable) et la **dépendance partielle** (effet moyen d'une variable sur la probabilité). On sauvegarde ensuite le **pipeline complet** pour garantir les mêmes transformations en production.

### Exercice 7.1 : importance par permutation

Calculez l'importance par permutation du gradient boosting réglé (`recherche.best_estimator_`) sur le test (10 répétitions, AUC). Quelles variables comptent le plus ?

<details><summary>Correction</summary>

```python
meilleur_modele = recherche.best_estimator_                  # pipeline complet : prétraitement + modèle
perm = permutation_importance(meilleur_modele, X_test, y_test, n_repeats=10, scoring="roc_auc",
                              random_state=42, n_jobs=-1)
imp = pd.DataFrame({"moyenne": perm.importances_mean, "ecart_type": perm.importances_std},
                   index=X_test.columns).sort_values("moyenne", ascending=False)
print(imp.round(4))
imp["moyenne"].plot(kind="barh", xerr=imp["ecart_type"], title="Importance par permutation").invert_yaxis()
plt.tight_layout()
plt.show()
# On permute les colonnes d'origine (avant encodage) : l'importance d'une variable catégorielle n'est pas éclatée.
```

</details>

### Exercice 7.2 : dépendance partielle de la note ESG

Calculez la dépendance partielle de `esg_score` pour le modèle réglé (`partial_dependence`) et tracez-la. Retrouve-t-on le seuil ESG injecté dans les données ?

<details><summary>Correction</summary>

```python
pd_res = partial_dependence(meilleur_modele, X_train, features=["esg_score"], grid_resolution=30, kind="average")
x_grille = pd_res["grid_values"][0]
y_moyen = pd_res["average"][0]

plt.plot(x_grille, y_moyen, "o-")
plt.axvline(5.5, color="red", linestyle="--", label="Seuil injecté (5,5)")
plt.xlabel("Note ESG")
plt.ylabel("Probabilité moyenne de collecte positive")
plt.legend()
plt.title("Dépendance partielle : ESG")
plt.show()
# La courbe monte avec la note. Cherchez une accélération autour du seuil 5,5 : elle est atténuée par le bruit
# et par la moyenne sur les autres variables. Une régression logistique simple ne produirait qu'une pente régulière.
```

</details>

### Exercice 7.3 : sauvegarder et recharger le modèle

1. Sauvegardez `meilleur_modele` avec `joblib.dump` dans `modele_collecte.joblib`.
2. Rechargez-le et vérifiez qu'il donne les mêmes prédictions.
3. Prédisez la probabilité pour un nouveau fonds fictif.

<details><summary>Correction</summary>

```python
joblib.dump(meilleur_modele, "modele_collecte.joblib")       # le pipeline entier : prétraitement + modèle
charge = joblib.load("modele_collecte.joblib")

print("Mêmes prédictions :", np.allclose(meilleur_modele.predict_proba(X_test), charge.predict_proba(X_test)))

nouveau = pd.DataFrame([{
    "perf_1a_pct": 8.0, "perf_3a_ann_pct": 7.0, "volatilite_pct": 10.0, "frais_pct": 0.4,
    "esg_score": 6.0, "tracking_error_pct": 0.8, "encours_meur": 800.0, "anciennete_ans": 6.0,
    "classe_actifs": "Actions", "style": "Passif",
}])
print("P(collecte positive) :", round(charge.predict_proba(nouveau)[0, 1], 3))
# Il faut conserver les versions de scikit-learn et de pandas avec le fichier : un modèle chargé
# avec une autre version peut se comporter différemment ou échouer.
```

</details>

## Module 8 : Mini-projet, ciblage avec critère métier

**Contexte** : l'équipe commerciale veut cibler des fonds à promouvoir auprès des distributeurs. Contacter un fonds qui aura bien une collecte positive rapporte 1 point ; contacter un fonds qui n'en aura pas coûte 0,6 point (temps, coût d'opportunité). Il faut choisir le seuil de décision qui maximise le gain, sans regarder le test pour le régler.

**Livrable** :

1. Probabilités **hors échantillon** du meilleur modèle sur le train (`cross_val_predict`).
2. Recherche du seuil qui maximise le gain moyen : gain = vrais positifs × 1 − faux positifs × 0,6.
3. Évaluation du seuil retenu sur le test (précision, rappel, gain, nombre de fonds ciblés).
4. Export des prédictions du test (`predictions_collecte.csv`) et d'une **fiche modèle** (`fiche_modele.csv`).
5. 3 lignes de recommandation (performance, risques, limites).

**Grille** : méthodologie sans fuite /6, seuil optimisé sur validation /4, évaluation test /3, exports /2, recommandation /3, lisibilité /2.

### Mini-projet

Réalisez les 5 livrables.

<details><summary>Correction</summary>

```python
GAIN_VP, COUT_FP = 1.0, 0.6

# 1) probabilités hors échantillon sur le train : chaque fonds est prédit par un modèle qui ne l'a pas vu
cv = StratifiedKFold(5, shuffle=True, random_state=42)
proba_oof = cross_val_predict(meilleur_modele, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

# 2) gain moyen pour chaque seuil
def gain_moyen(y_vrai, proba, seuil):
    cible = proba >= seuil
    vp = ((cible) & (y_vrai == 1)).sum()
    fp = ((cible) & (y_vrai == 0)).sum()
    return (GAIN_VP * vp - COUT_FP * fp) / len(y_vrai)

seuils = np.linspace(0.05, 0.95, 91)
gains = np.array([gain_moyen(y_train.to_numpy(), proba_oof, s) for s in seuils])
seuil_opt = seuils[gains.argmax()]
print(f"Seuil optimal (validation) : {seuil_opt:.2f} | gain moyen par fonds : {gains.max():.3f}")

plt.plot(seuils, gains)
plt.axvline(seuil_opt, color="red", linestyle="--", label=f"seuil = {seuil_opt:.2f}")
plt.xlabel("Seuil")
plt.ylabel("Gain moyen par fonds")
plt.legend()
plt.title("Choix du seuil selon le critère métier")
plt.show()

# 3) évaluation finale sur le test, avec le seuil figé
proba_test = meilleur_modele.predict_proba(X_test)[:, 1]
cible_test = (proba_test >= seuil_opt).astype(int)
print(f"Test : précision {precision_score(y_test, cible_test):.3f} | rappel {recall_score(y_test, cible_test):.3f} | "
      f"gain moyen {gain_moyen(y_test.to_numpy(), proba_test, seuil_opt):.3f} | fonds ciblés {cible_test.sum()} / {len(y_test)}")

# 4) exports
sortie = X_test.copy()
sortie["proba_collecte_positive"] = proba_test.round(4)
sortie["cible"] = cible_test
sortie["reel"] = y_test
sortie.to_csv("predictions_collecte.csv")

fiche = pd.DataFrame({"element": ["objectif", "modèle", "variables", "validation", "seuil", "AUC test", "limites"],
    "valeur": ["Prédire une collecte nette positive à un trimestre", type(meilleur_modele.named_steps["clf"]).__name__,
               ", ".join(num + cat), "5 plis stratifiés sur le train, test isolé",
               f"{seuil_opt:.2f} (gain 1 / coût 0,6)", round(roc_auc_score(y_test, proba_test), 3),
               "données simulées, pas de dimension temporelle, à revalider sur historique réel"]})
fiche.to_csv("fiche_modele.csv", index=False)
print(fiche)
# Recommandation : le boosting est retenu pour sa flexibilité, mais la régression logistique est quasi équivalente
# et plus simple à expliquer : le choix final se discute avec le comité. Le seuil est choisi sur des probabilités hors échantillon du train, puis figé avant le test,
# ce qui évite l'optimisme. Le gain réel dépend du coût réel d'un contact, à confirmer avec les équipes commerciales.
# Avant production : validation temporelle, suivi de la dérive des variables, recalibrage régulier et revue de conformité.
```

</details>

## Module 9 : QCM de validation

1. Pourquoi commencer par une baseline ? a) pour aller plus vite b) pour savoir si le modèle apprend mieux que le hasard ou la moyenne c) pour supprimer des variables d) pour régler les hyperparamètres
2. Dans une matrice de confusion `[[VN, FP], [FN, VP]]`, le rappel vaut : a) VP / (VP + FP) b) VP / (VP + FN) c) VN / (VN + FP) d) (VP + VN) / total
3. Une AUC de 0,5 signifie : a) un modèle parfait b) un classement au hasard c) 50 % d'erreurs sur les positifs d) un modèle inversé
4. Un arbre très profond avec AUC train = 1,0 et validation = 0,7 : a) sous-apprentissage b) surapprentissage c) modèle optimal d) fuite de cible
5. Quels modèles nécessitent une standardisation ? a) forêt aléatoire b) gradient boosting c) KNN et régression logistique régularisée d) arbre de décision
6. Pourquoi mettre le pré-traitement dans le `Pipeline` pour la validation croisée ? a) pour accélérer b) pour éviter la fuite de données entre plis c) pour supprimer les NaN d) pour changer le seuil
7. Un R² proche de 0 en régression signifie : a) un modèle parfait b) pas mieux que prédire la moyenne c) des résidus nuls d) un surapprentissage
8. Le score de silhouette sert à : a) évaluer un modèle supervisé b) évaluer la séparation des clusters c) mesurer la corrélation d) régler le seuil
9. Pourquoi ne pas régler le seuil sur le jeu de test ? a) c'est interdit par scikit-learn b) cela rendrait l'évaluation finale optimiste c) le test est trop petit d) le seuil n'a pas d'effet
10. Que sauvegarde `joblib.dump(pipeline, ...)` ? a) uniquement le modèle b) le pré-traitement et le modèle c) seulement les données d) seulement les métriques

**Corrigé** : 1-b, 2-b, 3-b, 4-b, 5-c, 6-b, 7-b, 8-b, 9-b, 10-b.

## Bonnes pratiques

- Toujours une baseline, un jeu de test isolé et une validation croisée stratifiée.
- Mettre pré-traitement, sélection de variables et modèle dans un seul `Pipeline`.
- Choisir la métrique selon le coût des erreurs : ne pas se limiter à l'accuracy.
- Comparer les modèles avec l'écart-type de la validation croisée, pas seulement la moyenne.
- Régler les hyperparamètres sur le train uniquement, évaluer le test une seule fois.
- Expliquer le modèle (importance, dépendance partielle) avant de le présenter à un comité.
- En finance de marché, valider dans le temps (`TimeSeriesSplit`) pour ne jamais entraîner sur le futur.
- Documenter le modèle (fiche), versionner les librairies, suivre la dérive en production.

## Extensions possibles

- XGBoost, LightGBM ou CatBoost pour le boosting.
- Calibration des probabilités (`CalibratedClassifierCV`).
- Déséquilibre de classes (`class_weight`, rééchantillonnage).
- Explications locales avec SHAP.
- Validation temporelle avec `TimeSeriesSplit` sur des historiques de VL.
- Suivi des expériences avec MLflow.
