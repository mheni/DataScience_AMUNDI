# Atelier 7 : Modèles de Machine Learning et deep learning pour la gestion d'actifs (version expliquée et commentée)

**Public** : participants gérants d'actifs, analystes, data analysts (niveau intermédiaire en Python)
**Durée** : 2 journées (environ 11 h, dont 2 h pour le deep learning avec Keras)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : Atelier 1 (pandas), Atelier 5 (préparation des données), Atelier 6 (sélection de variables)

**Contexte fil rouge** : l'équipe data d'un gérant d'actifs européen veut (1) **prédire** si un fonds aura une collecte nette positive le trimestre suivant (classification), (2) **estimer le montant** de cette collecte (régression), (3) **segmenter** les fonds en profils homogènes (clustering). Vous allez construire, comparer, régler, interpréter et sauvegarder ces modèles. Un dernier module présente le **deep learning avec Keras** sur un exemple d'images (chiffres manuscrits).

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les modèles sont pédagogiques : un modèle réel exigerait des données historiques datées, une validation temporelle et une revue de conformité.

## Comment lire cet atelier

- **Avant chaque code** : un encadré « Avant de coder » explique l'idée avec des mots simples, **sans formule mathématique**, et un exemple de gestion d'actifs.
- **Dans chaque code** : chaque ligne importante est commentée (le texte après `#` dit ce que fait la ligne).
- **Après chaque code** : une rubrique « Ce que vous devez constater » donne la lecture du résultat.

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
11. **Deep learning avec Keras** : convertir une image en vecteur, entraîner un réseau de neurones, prédire et lire les erreurs.

## Glossaire : les mots à connaître

| Mot | Signification simple | Exemple en gestion d'actifs |
|---|---|---|
| **Apprentissage supervisé** | on apprend à partir d'exemples dont on **connaît la réponse** (la cible) | prédire la collecte à partir de fonds dont on connaît la collecte passée |
| **Apprentissage non supervisé** | on cherche des **groupes** sans réponse connue | regrouper les fonds par profil |
| **Classification / régression** | prédire une **catégorie** (oui/non) / une **quantité** (un montant en M EUR) | collecte positive ou non / montant de la collecte |
| **Baseline** | un modèle « bête » de référence (toujours la même réponse) | toujours « collecte positive » |
| **Train / test** | données d'**entraînement** / données **jamais vues** pour évaluer honnêtement | 75 % / 25 % |
| **Hyperparamètre** | un réglage du modèle choisi **avant** l'entraînement (il ne s'apprend pas) | la profondeur d'un arbre |
| **Surapprentissage** | le modèle apprend par cœur le train et se trompe sur de nouveaux fonds | AUC de 1,0 sur le train et 0,7 sur le test |
| **Pipeline** | une chaîne d'étapes (pré-traitement, modèle) toujours appliquée dans le même ordre | standardiser, puis modéliser |
| **Seuil de décision** | la probabilité au-dessus de laquelle on déclare « collecte positive » | 0,5 par défaut, à régler selon le métier |

## Panorama des modèles, en mots simples

| Modèle | Comment il « raisonne » | Forces | Limites | Standardisation |
|---|---|---|---|---|
| **Régression logistique** | additionne des points (positifs ou négatifs) pour chaque variable et en déduit une probabilité | rapide, coefficients lisibles | relations linéaires | oui |
| **KNN** (plus proches voisins) | demande l'avis des **15 fonds les plus ressemblants** | simple | sensible à l'échelle, lent | oui |
| **Arbre de décision** | suite de questions oui/non (« frais < 0,8 % ? ») | règles lisibles | surapprend facilement | non |
| **Forêt aléatoire** | **vote** de centaines d'arbres entraînés sur des échantillons différents | robuste, peu de réglages | moins lisible | non |
| **Gradient boosting** | des arbres construits **à la suite**, chacun corrigeant les erreurs du précédent | souvent le plus précis | réglages plus fins | non |
| **Ridge** | une régression linéaire « assagie » pour variables corrélées | stable | linéaire | oui |
| **KMeans** | regroupe les fonds qui **se ressemblent** | segments simples | nombre de groupes à fixer | oui |
| **Réseau de neurones** | des couches de petits calculateurs, qui apprennent seules les bons réglages | images, textes, données complexes | demande beaucoup de données, difficile à expliquer | oui (pixels entre 0 et 1) |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et données | 25 min |
| 1 | Baseline, régression logistique, métriques, seuil | 100 min |
| 2 | Arbres, forêts, boosting, surapprentissage | 100 min |
| 3 | Comparer les modèles par validation croisée | 65 min |
| 4 | Réglage des hyperparamètres | 65 min |
| 5 | Régression : estimer le montant de collecte | 75 min |
| 6 | Clustering : segmenter les fonds | 65 min |
| 7 | Interprétation et sauvegarde | 55 min |
| 8 | Mini-projet : modèle de ciblage avec critère métier | 60 min |
| 9 | **Deep learning avec Keras : reconnaître des chiffres manuscrits** | 120 min |
| 10 | QCM et bilan | 20 min |

# Module 0 : Mise en place

## Avant de coder

**Que va-t-on fabriquer ?** 1 500 fonds décrits par des variables numériques (performance, volatilité, frais, note ESG, tracking error, encours, ancienneté) et catégorielles (classe d'actifs, style actif ou passif). Deux cibles :

- `flux_net_meur` : la collecte nette en M EUR (une **quantité** : régression) ;
- `collecte_positive` : 1 si le flux est positif, 0 sinon (une **catégorie** : classification).

**Le monde simulé.** La collecte dépend surtout de relations **linéaires** (plus de performance, moins de frais), avec deux **effets non linéaires** : un bonus quand la note ESG dépasse 5,5, et une pénalité de frais plus forte pour les fonds passifs. Beaucoup de **bruit** s'y ajoute. Cela permet de tester honnêtement si les modèles plus complexes (arbres, boosting) apportent quelque chose : cela dépend de la force des effets non linéaires face au bruit.

**Deux pré-traitements** (voir l'atelier 5) :
- `prep_lin` pour les modèles **sensibles à l'échelle** : standardisation des numériques, one-hot des catégories ;
- `prep_tree` pour les **arbres** : les numériques passent tels quels, les catégories sont encodées en entiers (les arbres n'ont pas besoin de standardisation).

```python
import numpy as np                                      # NumPy : calcul numérique et tirages aléatoires
import pandas as pd                                     # pandas : tableaux de données
import matplotlib.pyplot as plt                         # matplotlib : graphiques
import joblib                                           # sauvegarde et rechargement de modèles

from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold, cross_validate, cross_val_predict,
                                     validation_curve, learning_curve, GridSearchCV, RandomizedSearchCV)   # découpage et validation
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder   # mise à l'échelle et encodages
from sklearn.compose import ColumnTransformer           # pré-traitements différents selon les colonnes
from sklearn.pipeline import Pipeline                   # enchaînement d'étapes
from sklearn.dummy import DummyClassifier, DummyRegressor        # modèles « bêtes » de référence
from sklearn.linear_model import LogisticRegression, Ridge       # régression logistique et Ridge
from sklearn.neighbors import KNeighborsClassifier      # KNN
from sklearn.tree import DecisionTreeClassifier, export_text     # arbre de décision et affichage de ses règles
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)   # forêts et boosting
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report, RocCurveDisplay, precision_recall_curve,
                             mean_absolute_error, mean_squared_error, r2_score, silhouette_score)   # métriques
from sklearn.cluster import KMeans                      # clustering
from sklearn.decomposition import PCA                   # réduction de dimension (ACP)
from sklearn.inspection import permutation_importance, partial_dependence   # interprétation

rng = np.random.default_rng(42)                         # graine : résultats reproductibles
```

```python
n = 1500                                                # nombre de fonds
passif = rng.random(n) < 0.4                            # 40 % de fonds passifs (vrai/faux)
perf_1a = rng.normal(5, 4, n)                           # performance à 1 an

df = pd.DataFrame({
    "classe_actifs": rng.choice(["Actions", "Obligations", "Diversifié", "Monétaire", "Immobilier"], n,
                                p=[0.30, 0.25, 0.20, 0.15, 0.10]),
    "style": np.where(passif, "Passif", "Actif"),
    "perf_1a_pct": perf_1a,
    "perf_3a_ann_pct": 0.5 * perf_1a + rng.normal(3, 2, n),                    # liée à la performance à 1 an
    "volatilite_pct": np.abs(rng.normal(9, 5, n)),
    "frais_pct": np.clip(rng.normal(1.0 - 0.5 * passif, 0.3), 0.05, None),      # les fonds passifs sont moins chers
    "esg_score": np.clip(rng.normal(4, 1.5, n), 1, 7),                          # 7 = meilleur
    "tracking_error_pct": np.abs(rng.normal(2.0 - 1.2 * passif, 0.7)),          # écart à l'indice plus faible en passif
    "encours_meur": rng.lognormal(6.3, 0.9, n),
    "anciennete_ans": rng.integers(1, 26, n).astype(float),
})

# Score de collecte avec effets non linéaires (seuil ESG, pénalité de frais plus forte pour le passif)
score = (0.12 * (df["perf_1a_pct"] - 5) + 0.15 * (df["perf_3a_ann_pct"] - 5.5)
         - 1.0 * (df["frais_pct"] - 0.8) - 0.08 * (df["volatilite_pct"] - 9)
         - 0.4 * (df["tracking_error_pct"] - 1.5) + 0.25 * (df["esg_score"] - 4)
         + 0.8 * (df["esg_score"] >= 5.5)                                       # bonus ESG au-delà de 5,5 (effet de seuil)
         - 1.5 * passif * (df["frais_pct"] - 0.5).clip(lower=0))                # pénalité de frais renforcée pour le passif
df["flux_net_meur"] = 30 * score + rng.normal(0, 25, n)                         # collecte nette en M EUR (avec du bruit)
df["collecte_positive"] = (df["flux_net_meur"] > 0).astype(int)                 # 1 si le flux est positif

num = ["perf_1a_pct", "perf_3a_ann_pct", "volatilite_pct", "frais_pct", "esg_score",
       "tracking_error_pct", "encours_meur", "anciennete_ans"]                  # variables numériques
cat = ["classe_actifs", "style"]                                                # variables catégorielles
X = df[num + cat]                                                               # variables explicatives
y = df["collecte_positive"]                                                     # cible de classification

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)   # 75/25, mêmes proportions de la cible
print(X_train.shape, X_test.shape, "| part de collecte positive :", round(y.mean(), 3))

# Deux pré-traitements : standardisation + one-hot (modèles sensibles à l'échelle), ordinal sans standardisation (arbres)
prep_lin = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
prep_tree = ColumnTransformer([("num", "passthrough", num),
                               ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])
```

**Ce que vous devez constater** : 1 125 fonds pour l'entraînement et 375 pour le test, avec **49,7 %** de collecte positive : les deux classes sont équilibrées (une baseline plafonnera donc autour de 50 %).

# Module 1 : Baseline, régression logistique et métriques

## Avant de coder

**Toujours commencer par une baseline.** Une baseline est un modèle trivial : par exemple « toujours répondre la classe majoritaire ». Un vrai modèle n'a de valeur que s'il la **bat nettement**.

**La régression logistique** donne à chaque fonds une **probabilité** de collecte positive. Pour décider « oui » ou « non », on applique un **seuil** (0,5 par défaut) : au-dessus, on annonce « collecte positive ».

**Comment mesurer la qualité d'une classification ?** On croise ce que le modèle annonce et ce qui s'est vraiment passé :

| | Annoncé « positif » | Annoncé « négatif » |
|---|---|---|
| **Vraiment positif** | **VP** (vrai positif : bien détecté) | **FN** (faux négatif : fonds positif raté) |
| **Vraiment négatif** | **FP** (faux positif : fausse alerte) | **VN** (vrai négatif : bien écarté) |

| Métrique | Question à laquelle elle répond | En clair |
|---|---|---|
| **Accuracy** | quelle part de bonnes réponses ? | 85 % des fonds sont bien classés |
| **Précision** | parmi les fonds annoncés positifs, combien le sont vraiment ? | « quand le modèle crie au loup, a-t-il raison ? » |
| **Rappel** | parmi les vrais positifs, combien le modèle en détecte-t-il ? | « combien d'opportunités ai-je ratées ? » |
| **F1** | compromis entre précision et rappel | une note unique équilibrée |
| **AUC** | le modèle classe-t-il bien les positifs **avant** les négatifs, quel que soit le seuil ? (0,5 = hasard, 1 = parfait) | la qualité du classement |

**Le piège de l'accuracy.** Si 90 % des fonds sont négatifs, un modèle qui répond toujours « négatif » a 90 % d'accuracy sans rien apprendre.

### Exercice 1.1 : baseline

**Avant de coder.** `DummyClassifier(strategy="prior")` prédit toujours la classe la plus fréquente et fournit comme probabilité la proportion de cette classe : c'est le modèle « bête » de référence. `fit` l'entraîne, `predict` donne les classes, `predict_proba` les probabilités (la colonne `[:, 1]` est la probabilité de la classe 1).

1. Entraînez la baseline et calculez accuracy et AUC sur le test.
2. Pourquoi l'accuracy seule peut-elle tromper si les classes sont déséquilibrées ?

<details><summary>Correction</summary>

```python
dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)          # prédit toujours la classe majoritaire
proba = dummy.predict_proba(X_test)[:, 1]                                # probabilité de la classe 1 (constante)
print("Accuracy baseline :", round(accuracy_score(y_test, dummy.predict(X_test)), 3))   # part de bonnes réponses
print("AUC baseline      :", round(roc_auc_score(y_test, proba), 3))                    # 0.5 = hasard
# Avec 90 % de fonds de classe 0, un modèle qui répond toujours 0 obtient 90 % d'accuracy sans rien apprendre.
# Ici les classes sont assez équilibrées, mais on regarde toujours précision, rappel et AUC.
```

</details>

**Ce que vous devez constater** : la baseline obtient une accuracy de **0,504** et une AUC de **0,500** : c'est le niveau du hasard. Tout modèle doit faire nettement mieux.

### Exercice 1.2 : régression logistique

**Avant de coder.** On construit un `Pipeline` : étape 1 `prep_lin` (standardisation et one-hot), étape 2 `LogisticRegression`. Le pipeline garantit que le pré-traitement est appris sur le train seulement. On calcule ensuite les cinq métriques et la matrice de confusion.

1. Construisez et entraînez le pipeline.
2. Calculez accuracy, précision, rappel, F1 et AUC sur le test.
3. Affichez la matrice de confusion et le rapport de classification.

<details><summary>Correction</summary>

```python
logit = Pipeline([("prep", prep_lin), ("clf", LogisticRegression(max_iter=1000))])    # pré-traitement puis régression logistique
logit.fit(X_train, y_train)                                       # apprentissage sur le train

pred = logit.predict(X_test)                                      # classes prédites (0 ou 1)
proba = logit.predict_proba(X_test)[:, 1]                         # probabilité de collecte positive

print(f"Accuracy {accuracy_score(y_test, pred):.3f} | précision {precision_score(y_test, pred):.3f} | "
      f"rappel {recall_score(y_test, pred):.3f} | F1 {f1_score(y_test, pred):.3f} | AUC {roc_auc_score(y_test, proba):.3f}")

print(confusion_matrix(y_test, pred))                             # lignes = réel, colonnes = prédit : [[VN, FP], [FN, VP]]
print(classification_report(y_test, pred, target_names=["collecte <= 0", "collecte > 0"]))   # précision, rappel, F1 par classe
```

</details>

**Ce que vous devez constater** : accuracy **0,800**, précision 0,785, rappel 0,823, F1 0,803, AUC **0,898**. La matrice de confusion indique 147 vrais négatifs, **42 fausses alertes**, **33 opportunités ratées** et 153 vrais positifs. Le modèle est nettement meilleur que la baseline.

### Exercice 1.3 : courbe ROC et seuil de décision

**Avant de coder.** La **courbe ROC** montre, pour tous les seuils possibles, le compromis entre détecter les positifs et déclencher de fausses alertes : plus la courbe s'éloigne de la diagonale (le hasard), meilleur est le modèle. L'AUC est l'aire sous cette courbe.

**Le seuil** règle l'équilibre : un seuil **bas** détecte presque tous les positifs (rappel élevé) mais déclenche plus de fausses alertes (précision plus faible) ; un seuil **haut** fait peu d'alertes, plus fiables.

1. Tracez la courbe ROC.
2. Calculez précision et rappel pour les seuils 0,3 / 0,5 / 0,7.
3. Quel seuil pour éviter de rater des fonds positifs ? Et pour éviter les fausses alertes ?

<details><summary>Correction</summary>

```python
RocCurveDisplay.from_predictions(y_test, proba, name="Régression logistique")    # trace la courbe ROC
plt.plot([0, 1], [0, 1], "k--", label="Hasard")                                  # diagonale : un modèle sans pouvoir prédictif
plt.legend()                                                                     # légende
plt.title("Courbe ROC")                                                          # titre
plt.show()                                                                       # affiche

lignes = []
for seuil in [0.3, 0.5, 0.7]:                                                    # trois seuils à comparer
    p = (proba >= seuil).astype(int)                                             # classe 1 si la probabilité dépasse le seuil
    lignes.append({"seuil": seuil, "precision": precision_score(y_test, p),
                   "rappel": recall_score(y_test, p), "nb_alertes": int(p.sum())})
print(pd.DataFrame(lignes).round(3))
# Seuil bas : on détecte presque tous les positifs (rappel élevé) mais avec plus de fausses alertes (précision plus faible).
# Seuil haut : peu d'alertes, mais plus fiables. Le bon seuil dépend du coût de chaque erreur (module 8).
```

</details>

**Ce que vous devez constater**

| Seuil | Précision | Rappel | Nombre d'alertes |
|---|---|---|---|
| 0,3 | 0,725 | **0,952** | 244 |
| 0,5 | 0,785 | 0,823 | 195 |
| 0,7 | **0,867** | 0,667 | 143 |

Pour **ne rater aucune opportunité**, on choisit un seuil bas (0,3 : 95 % des positifs détectés, mais plus de fausses alertes). Pour **éviter les fausses alertes**, on choisit un seuil haut (0,7 : 87 % des alertes sont justes, mais un tiers des positifs est raté).

### Exercice 1.4 : lire les coefficients

**Avant de coder.** Chaque variable reçoit un **coefficient** : positif, elle pousse la probabilité à la hausse ; négatif, à la baisse. Comme les variables numériques sont standardisées, les coefficients sont **comparables** entre eux. `get_feature_names_out()` redonne les noms des colonnes après pré-traitement.

Affichez les coefficients triés par valeur absolue.

<details><summary>Correction</summary>

```python
noms = logit.named_steps["prep"].get_feature_names_out()                         # noms des colonnes après pré-traitement
coefs = pd.Series(logit.named_steps["clf"].coef_[0], index=noms).sort_values(key=np.abs, ascending=False)   # coefficients triés par importance
print(coefs.round(3).head(10))
# Variables numériques standardisées : coefficients comparables. Positif = hausse de probabilité (ESG, performance),
# négatif = baisse (frais, volatilité, tracking error). Un modèle linéaire ne représente ni le seuil ESG ni l'interaction
# frais x passif : les arbres pourront les capter, à condition que l'effet soit assez fort face au bruit.
```

</details>

**Ce que vous devez constater** : les coefficients les plus forts sont `esg_score` (+1,05), `frais_pct` (-0,90), `perf_1a_pct` (+0,90), `perf_3a_ann_pct` (+0,85), `volatilite_pct` (-0,80) et `tracking_error_pct` (-0,57), tous avec le signe attendu : plus de performance et de note ESG augmentent la probabilité de collecte, plus de frais, de volatilité et de tracking error la diminuent.

# Module 2 : Arbres, forêts, boosting et surapprentissage

## Avant de coder

- **Arbre de décision** : une suite de questions « oui/non » qui découpe les fonds en groupes (« la performance à 3 ans est-elle supérieure à 5 % ? »). Très lisible, mais **profond**, il finit par mémoriser le train : c'est le **surapprentissage**.
- **Forêt aléatoire** : on entraîne des centaines d'arbres sur des échantillons légèrement différents et on **vote**. Le vote réduit les erreurs individuelles.
- **Gradient boosting** : des arbres **construits à la suite**, chacun corrigeant les erreurs des précédents. Souvent le plus précis, mais avec plus de réglages.

**Détecter le surapprentissage.** On compare le score sur le **train** et sur la **validation**. Si le premier monte et le second stagne ou baisse, le modèle apprend par cœur. Deux courbes aident :
- la **courbe de validation** : on fait varier un réglage (la profondeur) ;
- la **courbe d'apprentissage** : on fait varier la **quantité de données**.

### Exercice 2.1 : un arbre lisible

**Avant de coder.** `max_depth=3` limite l'arbre à trois niveaux de questions : on peut le **lire**. `export_text` affiche les règles. Le nom des variables suit l'ordre de `prep_tree` : numériques d'abord, puis catégorielles.

1. Entraînez un arbre de profondeur 3.
2. Affichez ses règles.
3. Évaluez-le sur le test (AUC).

<details><summary>Correction</summary>

```python
arbre = Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))])   # arbre limité à 3 niveaux
arbre.fit(X_train, y_train)                                  # apprentissage

noms = list(num) + list(cat)                                 # prep_tree conserve l'ordre : numériques puis catégorielles
print(export_text(arbre.named_steps["clf"], feature_names=noms))     # règles de l'arbre, en texte
print("AUC test :", round(roc_auc_score(y_test, arbre.predict_proba(X_test)[:, 1]), 3))
# Les premières coupures portent sur les variables les plus discriminantes (ici performance à 3 ans, frais, ESG).
# Un arbre de profondeur 3 est très lisible mais peu performant (AUC bien inférieure à la régression logistique).
```

</details>

**Ce que vous devez constater** : la première question porte sur la performance à 3 ans (seuil à 4,43 %), puis sur les frais (0,60 % ou 0,86 %) et la note ESG (4,79). L'arbre est lisible mais son AUC test n'est que de **0,743**, contre 0,898 pour la régression logistique.

### Exercice 2.2 : surapprentissage avec la profondeur

**Avant de coder.** `validation_curve` entraîne le modèle pour chaque profondeur (1 à 15) en validation croisée et renvoie les scores sur le **train** et sur la **validation**. On trace les deux courbes : quand la courbe du train monte vers 1 alors que celle de la validation plafonne puis baisse, le modèle surapprend.

<details><summary>Correction</summary>

```python
profondeurs = np.arange(1, 16)                                             # profondeurs testées : 1 à 15
pipe = Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(random_state=42))])
cv = StratifiedKFold(5, shuffle=True, random_state=42)                     # 5 plis stratifiés

auc_train, auc_val = validation_curve(pipe, X_train, y_train, param_name="clf__max_depth",   # on fait varier max_depth de l'étape « clf »
                                      param_range=profondeurs, cv=cv, scoring="roc_auc")
plt.plot(profondeurs, auc_train.mean(axis=1), "o-", label="entraînement")  # AUC moyen sur le train
plt.plot(profondeurs, auc_val.mean(axis=1), "o-", label="validation")      # AUC moyen sur la validation
plt.xlabel("max_depth")                                                    # axe horizontal
plt.ylabel("AUC")                                                          # axe vertical
plt.legend()                                                               # légende
plt.title("Surapprentissage d'un arbre")                                   # titre
plt.show()                                                                 # affiche

meilleure = profondeurs[auc_val.mean(axis=1).argmax()]                     # profondeur au meilleur AUC de validation
print("Meilleure profondeur en validation :", meilleure)
# L'AUC d'entraînement monte vers 1 alors que celui de validation plafonne puis baisse :
# l'écart grandissant est le signe du surapprentissage.
```

</details>

**Ce que vous devez constater** : l'AUC d'entraînement monte vers 1 quand la profondeur augmente, alors que l'AUC de validation est maximal pour une profondeur de **4** puis baisse : au-delà, l'arbre **apprend par cœur**.

### Exercice 2.3 : forêt aléatoire et gradient boosting

**Avant de coder.** On entraîne deux modèles plus puissants et on compare leur AUC test à celui de la régression logistique. `n_estimators` = nombre d'arbres ; `min_samples_leaf=5` interdit les feuilles de moins de 5 fonds (limite le surapprentissage) ; `learning_rate` = vitesse à laquelle le boosting corrige ses erreurs.

<details><summary>Correction</summary>

```python
foret = Pipeline([("prep", prep_tree),
                  ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1))])   # 200 arbres
boost = Pipeline([("prep", prep_tree),
                  ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42))])   # 200 petits arbres successifs

for nom, modele in [("Régression logistique", logit), ("Forêt aléatoire", foret), ("Gradient boosting", boost)]:
    modele.fit(X_train, y_train)                                           # apprentissage
    auc = roc_auc_score(y_test, modele.predict_proba(X_test)[:, 1])        # AUC sur le test
    print(f"{nom:22s} AUC test = {auc:.3f}")
# Les trois AUC sont proches (environ 0,89) : ici la régression logistique n'est pas battue, car la relation
# est surtout linéaire et le bruit est important. Un modèle plus complexe n'est pas automatiquement meilleur ;
# il faut le confirmer par validation croisée (module suivant).
```

</details>

**Ce que vous devez constater** : AUC test de **0,898** pour la régression logistique, 0,886 pour la forêt et 0,893 pour le boosting : les trois sont très proches. Ici le modèle simple n'est pas battu, car la relation est surtout linéaire et le bruit important.

### Exercice 2.4 : courbe d'apprentissage

**Avant de coder.** `learning_curve` entraîne la forêt avec 25 %, 50 %, 75 % puis 100 % du train. Si la courbe de **validation** continue de monter, **plus de données aideraient**. Si elle plafonne loin de la courbe du train, il faut régulariser ou changer de variables.

<details><summary>Correction</summary>

```python
tailles, auc_tr, auc_va = learning_curve(foret, X_train, y_train, cv=5, scoring="roc_auc",
                                         train_sizes=np.linspace(0.25, 1.0, 4), n_jobs=-1, random_state=42)   # 4 tailles d'échantillon
plt.plot(tailles, auc_tr.mean(axis=1), "o-", label="entraînement")         # AUC sur le train
plt.plot(tailles, auc_va.mean(axis=1), "o-", label="validation")           # AUC sur la validation
plt.xlabel("Taille de l'échantillon d'entraînement")                       # axe horizontal
plt.ylabel("AUC")                                                          # axe vertical
plt.legend()                                                               # légende
plt.title("Courbe d'apprentissage (forêt aléatoire)")                      # titre
plt.show()                                                                 # affiche
# Si la courbe de validation continue de monter, plus de données aideraient.
# Si elle plafonne et reste loin de l'entraînement, il faut régulariser ou changer de variables.
```

</details>

**Ce que vous devez constater** : l'AUC d'entraînement reste à environ **0,985** tandis que l'AUC de validation plafonne à environ **0,865** dès 450 fonds. L'écart de 0,12 est un signe de surapprentissage : **plus de données n'amélioreraient guère** la forêt ; il vaudrait mieux régulariser ou enrichir les variables.

# Module 3 : Comparer les modèles par validation croisée

## Avant de coder

Un **seul découpage** train/test dépend du hasard : un modèle peut sembler meilleur parce que le test contenait des fonds plus faciles. La **validation croisée stratifiée** répète l'évaluation sur 5 plis (« stratifiée » = chaque pli garde la même proportion de la cible) et fournit une **moyenne** et un **écart-type** (voir l'atelier 2).

**Règle de lecture.** Deux modèles dont l'AUC diffère de **moins d'un écart-type** ne sont pas distinguables de façon fiable : à performance proche, on préfère le modèle le plus simple.

Le pré-traitement reste **dans le `Pipeline`** pour éviter toute fuite de données entre plis. Le jeu de test reste **intact** jusqu'à l'évaluation finale.

### Exercice 3.1 : tableau comparatif

**Avant de coder.** `cross_validate` évalue chaque modèle sur 5 plis avec plusieurs scores à la fois. On résume dans un tableau (moyenne et écart-type de l'AUC) trié par AUC.

Comparez : baseline, régression logistique, KNN (k = 15), arbre (profondeur 4), forêt, gradient boosting.

<details><summary>Correction</summary>

```python
modeles = {                                                            # nom -> pipeline
    "Baseline": Pipeline([("prep", prep_lin), ("clf", DummyClassifier(strategy="prior"))]),
    "Logistique": Pipeline([("prep", prep_lin), ("clf", LogisticRegression(max_iter=1000))]),
    "KNN (k=15)": Pipeline([("prep", prep_lin), ("clf", KNeighborsClassifier(n_neighbors=15))]),
    "Arbre (prof. 4)": Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=4, random_state=42))]),
    "Forêt": foret,
    "Boosting": boost,
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)                 # 5 plis stratifiés

lignes = []
for nom, m in modeles.items():                                         # pour chaque modèle
    res = cross_validate(m, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)   # 3 scores sur 5 plis
    lignes.append({"modele": nom,
                   "accuracy": res["test_accuracy"].mean(),
                   "f1": res["test_f1"].mean(),
                   "auc": res["test_roc_auc"].mean(),
                   "auc_std": res["test_roc_auc"].std()})              # écart-type : la stabilité
comparaison = pd.DataFrame(lignes).set_index("modele").sort_values("auc", ascending=False).round(3)
print(comparaison)

comparaison["auc"].plot(kind="barh", xerr=comparaison["auc_std"], title="AUC en validation croisée").invert_yaxis()   # barres avec écart-type
plt.xlim(0.4, 1)                                                       # axe de 0,4 à 1
plt.tight_layout()                                                     # marges
plt.show()                                                             # affiche
# Lire les écarts avec l'écart-type : deux modèles dont l'AUC diffère de moins d'un écart-type
# ne sont pas distinguables de façon fiable. Ici la régression logistique est en tête (environ 0,89), devant le
# boosting et la forêt (0,87 à 0,88) : à performance proche, le modèle le plus simple est préférable.
```

</details>

**Ce que vous devez constater**

| Modèle | Accuracy | F1 | AUC | Écart-type AUC |
|---|---|---|---|---|
| Logistique | 0,809 | 0,807 | **0,887** | 0,020 |
| Boosting | 0,782 | 0,778 | 0,876 | 0,020 |
| Forêt | 0,788 | 0,784 | 0,868 | 0,018 |
| KNN (k = 15) | 0,763 | 0,763 | 0,852 | 0,018 |
| Arbre (prof. 4) | 0,698 | 0,694 | 0,761 | 0,038 |
| Baseline | 0,502 | 0,000 | 0,500 | 0,000 |

La régression logistique est en tête, mais son avance sur le boosting (0,011) est **inférieure à un écart-type** (0,020) : les deux ne sont pas distinguables de façon fiable. À performance proche, on retient le modèle **le plus simple**.

### Exercice 3.2 : stabilité selon le découpage

**Avant de coder.** On compare l'AUC de la forêt avec deux façons de découper : `KFold` sans mélange (les plis suivent l'ordre des lignes) et `StratifiedKFold` mélangé (avec deux graines). Si les données sont ordonnées (par date, par classe), le découpage sans mélange donne des plis non représentatifs.

<details><summary>Correction</summary>

```python
from sklearn.model_selection import cross_val_score                      # score en validation croisée

def auc_foret(cv):
    """AUC de la forêt en validation croisée pour une stratégie de découpage donnée."""
    return cross_val_score(foret, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

kf = auc_foret(KFold(5, shuffle=False))                                  # découpage sans mélange
print("KFold sans mélange :", kf.round(3), "| moyenne", kf.mean().round(3))

for graine in [1, 2]:                                                    # deux graines différentes
    skf = auc_foret(StratifiedKFold(5, shuffle=True, random_state=graine))
    print(f"StratifiedKFold graine {graine} :", skf.round(3), "| moyenne", skf.mean().round(3))
# La moyenne varie peu, mais chaque pli peut s'écarter de plusieurs points d'AUC : c'est pourquoi on
# rapporte moyenne et écart-type. Sans mélange, si les données sont ordonnées (par date, par classe), les plis
# ne sont pas représentatifs. Pour des séries temporelles réelles : TimeSeriesSplit, jamais de mélange.
```

</details>

**Ce que vous devez constater** : la moyenne varie peu (0,863 sans mélange, 0,861 et 0,867 avec deux graines), mais **chaque pli** peut s'écarter de plusieurs points (de 0,825 à 0,894). C'est pourquoi on rapporte toujours la moyenne **et** l'écart-type.

# Module 4 : Réglage des hyperparamètres

## Avant de coder

Les **hyperparamètres** sont les réglages du modèle choisis **avant** l'entraînement (profondeur, nombre d'arbres, vitesse d'apprentissage). Ils ne s'apprennent pas : on les choisit **par validation croisée**.

| Méthode | Principe | Quand |
|---|---|---|
| `GridSearchCV` | teste **toutes** les combinaisons d'une grille | peu de paramètres |
| `RandomizedSearchCV` | tire un nombre fixé de combinaisons **au hasard** | beaucoup de paramètres |

**Coût.** 2 valeurs × 3 valeurs × 2 valeurs = 12 combinaisons, chacune évaluée sur 3 plis : 36 entraînements. Le coût explose vite.

**Règle d'or.** Le réglage se fait sur le **train** ; le test n'est utilisé **qu'une fois**, à la fin.

### Exercice 4.1 : GridSearchCV sur le gradient boosting

**Avant de coder.** On définit une **grille** de valeurs pour trois hyperparamètres. Le préfixe `clf__` indique que le paramètre appartient à l'étape `clf` du pipeline. `best_params_` donne la meilleure combinaison, `best_score_` son AUC de validation.

<details><summary>Correction</summary>

```python
grille = {                                       # valeurs à tester pour chaque hyperparamètre
    "clf__learning_rate": [0.03, 0.1],
    "clf__max_depth": [2, 3, 4],
    "clf__max_iter": [100, 200],
}
recherche = GridSearchCV(boost, grille, cv=3, scoring="roc_auc", n_jobs=-1)   # teste toutes les combinaisons, sur 3 plis
recherche.fit(X_train, y_train)                  # lance la recherche (sur le train uniquement)

print("Meilleurs paramètres :", recherche.best_params_)
print("AUC validation (CV) :", round(recherche.best_score_, 3))
print("AUC test            :", round(roc_auc_score(y_test, recherche.predict_proba(X_test)[:, 1]), 3))   # le test n'est utilisé qu'ici

resultats = pd.DataFrame(recherche.cv_results_)[["params", "mean_test_score", "std_test_score"]]   # toutes les combinaisons et leurs scores
print(resultats.sort_values("mean_test_score", ascending=False).head(5).round(3))
# 2 x 3 x 2 = 12 combinaisons x 3 plis = 36 entraînements. Le coût croît très vite avec le nombre de paramètres.
# Le meilleur modèle est peu profond (max_depth=2) : la structure est plutôt additive, donc peu d'interactions à capter.
```

</details>

**Ce que vous devez constater** : meilleurs paramètres `learning_rate = 0,1`, `max_depth = 2`, `max_iter = 100`, avec une AUC de validation de **0,873** et une AUC test de **0,891**. Le modèle retenu est très peu profond : la structure est surtout additive.

### Exercice 4.2 : RandomizedSearchCV sur la forêt

**Avant de coder.** `RandomizedSearchCV(..., n_iter=10)` tire 10 combinaisons au hasard parmi les valeurs proposées : beaucoup plus rapide qu'une grille complète. On compare avec une forêt aux paramètres par défaut.

<details><summary>Correction</summary>

```python
distributions = {                                   # valeurs possibles pour chaque hyperparamètre
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [4, 6, 8, 12, None],
    "clf__min_samples_leaf": [1, 3, 5, 10, 15],
    "clf__max_features": ["sqrt", 0.5],
}
alea = RandomizedSearchCV(foret, distributions, n_iter=10, cv=3, scoring="roc_auc",
                          random_state=42, n_jobs=-1)       # 10 combinaisons tirées au hasard, évaluées sur 3 plis
alea.fit(X_train, y_train)                                  # lance la recherche
print("Meilleurs paramètres :", alea.best_params_)
print("AUC validation :", round(alea.best_score_, 3))

defaut = Pipeline([("prep", prep_tree), ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))])   # forêt non réglée
defaut.fit(X_train, y_train)
print("AUC test (réglé)  :", round(roc_auc_score(y_test, alea.predict_proba(X_test)[:, 1]), 3))
print("AUC test (défaut) :", round(roc_auc_score(y_test, defaut.predict_proba(X_test)[:, 1]), 3))
# Le gain du réglage est souvent modeste par rapport au choix des variables et de la famille de modèle.
```

</details>

**Ce que vous devez constater** : la forêt réglée obtient une AUC test de **0,885** contre **0,883** pour la forêt par défaut : le **gain du réglage est quasi nul**. Le choix des variables et du type de modèle pèse bien plus.

# Module 5 : Régression, estimer le montant de collecte

## Avant de coder

On prédit maintenant `flux_net_meur`, une **quantité continue** (en M EUR). Trois métriques :

| Métrique | En clair | Lecture |
|---|---|---|
| **MAE** (erreur absolue moyenne) | l'erreur moyenne du modèle, **dans l'unité de la cible** | MAE de 20 : le modèle se trompe en moyenne de 20 M EUR |
| **RMSE** | comme la MAE mais **pénalise davantage les grosses erreurs** | toujours supérieure ou égale à la MAE |
| **R²** | la part de la variabilité du flux **expliquée** par le modèle | 1 = parfait ; **0 = pas mieux que prédire la moyenne** |

La **baseline** est ici la moyenne : son R² vaut environ 0 par construction. Un modèle doit la battre nettement.

### Exercice 5.1 : baseline et modèles de régression

**Avant de coder.** On sépare à nouveau les données, cette fois avec `flux_net_meur` comme cible (et sans `collecte_positive`, qui en découle : ce serait une fuite). On entraîne quatre modèles et on compare MAE, RMSE et R² sur le test.

<details><summary>Correction</summary>

```python
yr = df["flux_net_meur"]                                                               # cible de régression
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, yr, test_size=0.25, random_state=42)

modeles_reg = {
    "Baseline (moyenne)": Pipeline([("prep", prep_lin), ("reg", DummyRegressor(strategy="mean"))]),    # prédit toujours la moyenne
    "Ridge": Pipeline([("prep", prep_lin), ("reg", Ridge(alpha=1.0))]),                                # régression linéaire stable
    "Forêt": Pipeline([("prep", prep_tree),
                       ("reg", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1))]),
    "Boosting": Pipeline([("prep", prep_tree),
                          ("reg", HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42))]),
}
lignes, predictions = [], {}
for nom, m in modeles_reg.items():
    m.fit(Xr_train, yr_train)                                                          # apprentissage
    p = m.predict(Xr_test)                                                             # prédictions sur le test
    predictions[nom] = p                                                               # on garde les prédictions pour les graphiques
    lignes.append({"modele": nom, "MAE": mean_absolute_error(yr_test, p),
                   "RMSE": np.sqrt(mean_squared_error(yr_test, p)), "R2": r2_score(yr_test, p)})
print(pd.DataFrame(lignes).set_index("modele").round(3))
# R2 de la baseline proche de 0 par construction. Ridge fait mieux que la forêt et le boosting (R2 d'environ 0,68),
# car la relation est surtout linéaire. Le bruit simulé (écart-type 25) limite le R2 maximal atteignable.
```

</details>

**Ce que vous devez constater**

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (moyenne) | 35,6 | 44,8 | 0,000 |
| **Ridge** | **20,1** | **25,4** | **0,679** |
| Forêt | 21,4 | 26,9 | 0,639 |
| Boosting | 21,0 | 26,0 | 0,663 |

Le modèle linéaire **Ridge** est le meilleur : il se trompe en moyenne de **20 M EUR** contre 36 M EUR pour la baseline, et explique environ **68 %** de la variabilité des flux. Le reste correspond au bruit simulé.

### Exercice 5.2 : résidus

**Avant de coder.** Un **résidu** est l'erreur sur un fonds (réel moins prédit). Deux graphiques : prédit contre réel (les points doivent suivre la diagonale) et l'histogramme des résidus (centré sur 0, sans structure). Une forme en entonnoir ou en courbe signalerait un problème.

<details><summary>Correction</summary>

```python
meilleur_nom = min(lignes, key=lambda l: l["RMSE"])["modele"]        # modèle à la plus petite erreur RMSE
p = predictions[meilleur_nom]                                        # ses prédictions
residus = yr_test - p                                                # erreurs : réel - prédit

fig, axes = plt.subplots(1, 2, figsize=(11, 4))                      # deux graphiques côte à côte
axes[0].scatter(yr_test, p, s=8, alpha=0.5)                          # chaque point = un fonds du test
lim = [yr_test.min(), yr_test.max()]
axes[0].plot(lim, lim, "r--")                                        # diagonale : prédiction parfaite
axes[0].set_xlabel("Réel (M EUR)")                                   # axe horizontal
axes[0].set_ylabel("Prédit (M EUR)")                                 # axe vertical
axes[0].set_title(f"{meilleur_nom} : prédit vs réel")                # titre
axes[1].hist(residus, bins=40)                                       # histogramme des résidus
axes[1].set_title("Résidus")                                         # titre
plt.tight_layout()                                                   # marges
plt.show()                                                           # affiche
print(f"Moyenne des résidus : {residus.mean():.2f} | écart-type : {residus.std():.2f}")
# Des résidus centrés autour de 0 et sans structure sont bon signe. Une forme en entonnoir ou en courbe
# signalerait une variance non constante ou une relation manquée.
```

</details>

**Ce que vous devez constater** : les résidus sont centrés (moyenne de 0,95) et leur écart-type est de **25,4**, quasiment égal au bruit simulé (25) : le modèle a capté presque tout le signal possible. Aucune structure particulière ne ressort.

# Module 6 : Clustering, segmenter les fonds

## Avant de coder

Le **clustering** est **non supervisé** : pas de cible, on cherche simplement des **groupes de fonds qui se ressemblent**.

**KMeans** : on choisit le nombre de groupes k ; l'algorithme place k « centres » et rattache chaque fonds au centre le plus proche, puis ajuste les centres jusqu'à stabilité. Comme il mesure des distances, il faut **standardiser** les variables (sinon l'encours en milliards écraserait tout).

**Combien de groupes ?** Deux repères :
- la **silhouette** (de -1 à 1) : à quel point chaque fonds est plus proche de son groupe que des autres. Plus c'est haut, mieux c'est ; sous 0,25, la structure est faible ;
- l'**inertie** (méthode du coude) : la dispersion à l'intérieur des groupes, qui diminue toujours quand k augmente : on cherche le « coude » où le gain ralentit.

**L'ACP** (analyse en composantes principales) résume les 5 variables en **2 axes** pour dessiner les fonds sur un plan.

**Le vrai test d'un segment** : peut-on lui donner un **nom métier** compréhensible par un gérant ?

### Exercice 6.1 : choisir le nombre de clusters

1. Standardisez `perf_1a_pct`, `volatilite_pct`, `frais_pct`, `esg_score`, `tracking_error_pct`.
2. Pour k de 2 à 8, calculez l'inertie et le score de silhouette.
3. Tracez les deux courbes et choisissez k.

<details><summary>Correction</summary>

```python
vars_cluster = ["perf_1a_pct", "volatilite_pct", "frais_pct", "esg_score", "tracking_error_pct"]   # variables de segmentation
Z = StandardScaler().fit_transform(df[vars_cluster])       # standardisation : KMeans est sensible à l'échelle

lignes = []
for k in range(2, 9):                                      # on teste 2 à 8 groupes
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)      # n_init=10 : 10 essais, on garde le meilleur
    lignes.append({"k": k, "inertie": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
res_k = pd.DataFrame(lignes).set_index("k")
print(res_k.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))          # deux courbes côte à côte
res_k["inertie"].plot(marker="o", ax=axes[0], title="Inertie (méthode du coude)")
res_k["silhouette"].plot(marker="o", ax=axes[1], title="Silhouette")
plt.tight_layout()                                         # marges
plt.show()                                                 # affiche
k_choisi = int(res_k["silhouette"].idxmax())               # k au score de silhouette maximal
print("k retenu (silhouette max) :", k_choisi)
# La silhouette reste faible (moins de 0,2) : les données n'ont pas de groupes nets. Elle est maximale à k=2, qui sépare
# surtout gestion active et passive. Un k plus grand n'est utile que s'il produit des segments interprétables.
```

</details>

**Ce que vous devez constater** : la silhouette est maximale pour **k = 2** (0,194) puis redescend vers 0,15. Toutes les valeurs sont **faibles** (moins de 0,2) : les fonds ne forment pas de groupes nettement séparés. Le découpage en 2 groupes reflète surtout la gestion active contre passive.

### Exercice 6.2 : profiler les segments

**Avant de coder.** On entraîne KMeans avec le k retenu, on ajoute le numéro de segment à `df`, puis on calcule la **moyenne de chaque variable par segment** (`groupby` + `agg`) et la composition active/passif. On donne ensuite un **nom métier** à chaque segment.

<details><summary>Correction</summary>

```python
km = KMeans(n_clusters=k_choisi, n_init=10, random_state=42).fit(Z)    # modèle final
df["segment"] = km.labels_                                             # numéro de segment de chaque fonds

profil = df.groupby("segment").agg(                                    # statistiques par segment
    nb_fonds=("segment", "size"),
    perf_1a=("perf_1a_pct", "mean"), volatilite=("volatilite_pct", "mean"),
    frais=("frais_pct", "mean"), esg=("esg_score", "mean"), tracking_error=("tracking_error_pct", "mean"),
    taux_collecte_positive=("collecte_positive", "mean"),
).round(2)
print(profil)
print(pd.crosstab(df["segment"], df["style"], normalize="index").round(2))     # part d'actif et de passif dans chaque segment
# Segment 0 : gestion active chère (frais d'environ 1,04 %, tracking error d'environ 2,1), 94 % d'actifs, collecte positive dans 38 % des cas.
# Segment 1 : passif à bas coût (frais d'environ 0,5 %, tracking error d'environ 0,9), collecte positive dans 65 % des cas.
# Le nom doit raconter un profil compréhensible par un gérant.
```

</details>

**Ce que vous devez constater**

| Segment | Fonds | Frais | Tracking error | Part d'actif | Collecte positive |
|---|---|---|---|---|---|
| 0 : gestion active chère | 826 | 1,04 % | 2,12 | 94 % | **38 %** |
| 1 : passif à bas coût | 674 | 0,51 % | 0,87 | 19 % | **65 %** |

Les noms métier donnent du sens aux segments : les fonds passifs à bas coût collectent nettement plus souvent que les fonds actifs chers.

### Exercice 6.3 : visualiser avec une ACP

**Avant de coder.** L'ACP projette les 5 dimensions sur 2 axes qui conservent le plus d'information. `explained_variance_ratio_` indique la part d'information conservée par chaque axe.

<details><summary>Correction</summary>

```python
pca = PCA(n_components=2, random_state=42)                 # ACP à 2 axes
Z2 = pca.fit_transform(Z)                                  # projection des fonds sur ces 2 axes
print("Variance expliquée :", pca.explained_variance_ratio_.round(3), "| cumulée :", pca.explained_variance_ratio_.sum().round(3))

plt.scatter(Z2[:, 0], Z2[:, 1], c=df["segment"], s=8, cmap="tab10", alpha=0.7)   # un point par fonds, couleur = segment
plt.xlabel("Composante 1")                                 # axe horizontal
plt.ylabel("Composante 2")                                 # axe vertical
plt.title("Segments de fonds (projection ACP)")            # titre
plt.show()                                                 # affiche
# Les 2 axes ne résument qu'une partie de l'information : un chevauchement visuel ne prouve pas
# que les segments sont mal séparés dans l'espace d'origine.
```

</details>

**Ce que vous devez constater** : les deux axes conservent **49,7 %** de l'information (29,0 % + 20,7 %) : la projection est utile mais incomplète. Un chevauchement visuel des segments ne prouve pas qu'ils soient mal séparés.

# Module 7 : Interprétation et sauvegarde

## Avant de coder

Un comité exige de **comprendre pourquoi** un modèle prédit. Deux outils :

- **L'importance par permutation** : on mélange une variable sur le test et on regarde de combien l'AUC baisse (voir l'atelier 6). Si l'AUC chute, la variable comptait.
- **La dépendance partielle** : l'**effet moyen** d'une variable sur la probabilité prédite, toutes choses égales par ailleurs. Elle répond à « si la note ESG passe de 3 à 6, comment évolue en moyenne la probabilité de collecte positive ? ».

**Sauvegarder le pipeline complet** (pré-traitement + modèle) avec `joblib` garantit que les **mêmes transformations** sont appliquées en production. Conservez aussi les **versions** de scikit-learn et de pandas : un modèle rechargé avec une autre version peut se comporter différemment.

### Exercice 7.1 : importance par permutation

**Avant de coder.** On utilise le pipeline complet du meilleur boosting trouvé en 4.1 (`recherche.best_estimator_`). On permute les **colonnes d'origine** (avant encodage) : l'importance d'une variable catégorielle n'est donc pas éclatée en plusieurs colonnes.

<details><summary>Correction</summary>

```python
meilleur_modele = recherche.best_estimator_                  # pipeline complet : prétraitement + modèle réglé
perm = permutation_importance(meilleur_modele, X_test, y_test, n_repeats=10, scoring="roc_auc",
                              random_state=42, n_jobs=-1)    # 10 mélanges par variable, mesure : baisse d'AUC
imp = pd.DataFrame({"moyenne": perm.importances_mean, "ecart_type": perm.importances_std},
                   index=X_test.columns).sort_values("moyenne", ascending=False)
print(imp.round(4))
imp["moyenne"].plot(kind="barh", xerr=imp["ecart_type"], title="Importance par permutation").invert_yaxis()   # barres avec écart-type
plt.tight_layout()                                           # marges
plt.show()                                                   # affiche
# On permute les colonnes d'origine (avant encodage) : l'importance d'une variable catégorielle n'est pas éclatée.
```

</details>

**Ce que vous devez constater** : `esg_score` est la variable la plus importante (**0,111**), suivie de `perf_1a_pct` (0,092), `perf_3a_ann_pct` (0,058), `frais_pct` (0,052), `volatilite_pct` (0,032) et `tracking_error_pct` (0,020). `classe_actifs`, `style`, `anciennete_ans` et `encours_meur` sont **proches de 0** : le modèle peut s'en passer.

### Exercice 7.2 : dépendance partielle de la note ESG

**Avant de coder.** `partial_dependence` fait varier la note ESG sur 30 valeurs, en gardant tous les autres fonds tels quels, et moyenne la probabilité prédite. On trace la courbe et on marque le seuil injecté (5,5).

<details><summary>Correction</summary>

```python
pd_res = partial_dependence(meilleur_modele, X_train, features=["esg_score"], grid_resolution=30, kind="average")   # effet moyen de la note ESG
x_grille = pd_res["grid_values"][0]                          # les 30 valeurs de note ESG testées
y_moyen = pd_res["average"][0]                               # probabilité moyenne correspondante

plt.plot(x_grille, y_moyen, "o-")                            # courbe
plt.axvline(5.5, color="red", linestyle="--", label="Seuil injecté (5,5)")   # le seuil réel du simulateur
plt.xlabel("Note ESG")                                       # axe horizontal
plt.ylabel("Probabilité moyenne de collecte positive")       # axe vertical
plt.legend()                                                 # légende
plt.title("Dépendance partielle : ESG")                      # titre
plt.show()                                                   # affiche
# La courbe monte avec la note. Cherchez une accélération autour du seuil 5,5 : elle est atténuée par le bruit
# et par la moyenne sur les autres variables. Une régression logistique simple ne produirait qu'une pente régulière.
```

</details>

**Ce que vous devez constater** : la probabilité moyenne de collecte positive est d'environ **0,37** pour une note ESG inférieure à 3, puis monte à 0,49 (note 4,2), 0,57 (4,9), 0,70 (5,7) et **0,80** (6,4). La montée est forte entre 4 et 6,5, dans la zone du seuil injecté à 5,5, mais lissée par le bruit.

### Exercice 7.3 : sauvegarder et recharger le modèle

**Avant de coder.** `joblib.dump(objet, fichier)` écrit le pipeline dans un fichier ; `joblib.load` le relit. On vérifie que le modèle rechargé donne **exactement les mêmes prédictions**, puis on prédit pour un **nouveau fonds** décrit dans un petit tableau d'une ligne (mêmes colonnes que `X`).

<details><summary>Correction</summary>

```python
joblib.dump(meilleur_modele, "modele_collecte.joblib")       # écrit le pipeline entier : prétraitement + modèle
charge = joblib.load("modele_collecte.joblib")               # le relit

print("Mêmes prédictions :", np.allclose(meilleur_modele.predict_proba(X_test), charge.predict_proba(X_test)))

nouveau = pd.DataFrame([{                                    # un fonds fictif, mêmes colonnes que X
    "perf_1a_pct": 8.0, "perf_3a_ann_pct": 7.0, "volatilite_pct": 10.0, "frais_pct": 0.4,
    "esg_score": 6.0, "tracking_error_pct": 0.8, "encours_meur": 800.0, "anciennete_ans": 6.0,
    "classe_actifs": "Actions", "style": "Passif",
}])
print("P(collecte positive) :", round(charge.predict_proba(nouveau)[0, 1], 3))     # probabilité pour ce nouveau fonds
# Il faut conserver les versions de scikit-learn et de pandas avec le fichier : un modèle chargé
# avec une autre version peut se comporter différemment ou échouer.
```

</details>

**Ce que vous devez constater** : le modèle rechargé donne **exactement les mêmes prédictions** (`True`). Pour le nouveau fonds (actions passif, frais de 0,4 %, note ESG de 6), la probabilité de collecte positive est de **0,98**.

# Module 8 : Mini-projet, ciblage avec critère métier

## Avant de coder

**Contexte.** L'équipe commerciale veut cibler des fonds à promouvoir auprès des distributeurs. Contacter un fonds qui aura bien une collecte positive **rapporte 1 point** ; contacter un fonds qui n'en aura pas **coûte 0,6 point** (temps, coût d'opportunité). Il faut choisir le **seuil de décision qui maximise le gain**.

**Comment éviter de tricher ?**
1. On calcule des probabilités **hors échantillon** sur le train avec `cross_val_predict` : chaque fonds est prédit par un modèle qui **ne l'a pas vu**.
2. On cherche le seuil optimal sur ces probabilités.
3. On **fige** ce seuil et on l'évalue **une seule fois** sur le test.

**Livrables** : le seuil, l'évaluation sur le test, l'export des prédictions (`predictions_collecte.csv`), la fiche modèle (`fiche_modele.csv`) et 3 lignes de recommandation.

**Grille** : méthodologie sans fuite /6, seuil optimisé sur validation /4, évaluation test /3, exports /2, recommandation /3, lisibilité /2.

### Mini-projet

Réalisez les 5 livrables.

<details><summary>Correction</summary>

```python
GAIN_VP, COUT_FP = 1.0, 0.6                                  # gain d'un vrai positif, coût d'un faux positif

# 1) probabilités hors échantillon sur le train : chaque fonds est prédit par un modèle qui ne l'a pas vu
cv = StratifiedKFold(5, shuffle=True, random_state=42)
proba_oof = cross_val_predict(meilleur_modele, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

# 2) gain moyen pour chaque seuil
def gain_moyen(y_vrai, proba, seuil):
    cible = proba >= seuil                                   # fonds ciblés (probabilité au-dessus du seuil)
    vp = ((cible) & (y_vrai == 1)).sum()                     # ciblés qui ont vraiment une collecte positive
    fp = ((cible) & (y_vrai == 0)).sum()                     # ciblés qui n'en ont pas
    return (GAIN_VP * vp - COUT_FP * fp) / len(y_vrai)       # gain moyen par fonds

seuils = np.linspace(0.05, 0.95, 91)                         # 91 seuils candidats
gains = np.array([gain_moyen(y_train.to_numpy(), proba_oof, s) for s in seuils])   # gain pour chacun
seuil_opt = seuils[gains.argmax()]                           # seuil au gain maximal
print(f"Seuil optimal (validation) : {seuil_opt:.2f} | gain moyen par fonds : {gains.max():.3f}")

plt.plot(seuils, gains)                                      # courbe du gain selon le seuil
plt.axvline(seuil_opt, color="red", linestyle="--", label=f"seuil = {seuil_opt:.2f}")   # seuil optimal
plt.xlabel("Seuil")                                          # axe horizontal
plt.ylabel("Gain moyen par fonds")                           # axe vertical
plt.legend()                                                 # légende
plt.title("Choix du seuil selon le critère métier")          # titre
plt.show()                                                   # affiche

# 3) évaluation finale sur le test, avec le seuil figé
proba_test = meilleur_modele.predict_proba(X_test)[:, 1]
cible_test = (proba_test >= seuil_opt).astype(int)
print(f"Test : précision {precision_score(y_test, cible_test):.3f} | rappel {recall_score(y_test, cible_test):.3f} | "
      f"gain moyen {gain_moyen(y_test.to_numpy(), proba_test, seuil_opt):.3f} | fonds ciblés {cible_test.sum()} / {len(y_test)}")

# 4) exports
sortie = X_test.copy()
sortie["proba_collecte_positive"] = proba_test.round(4)      # probabilité prédite
sortie["cible"] = cible_test                                 # fonds ciblé ou non
sortie["reel"] = y_test                                      # réalité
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

**Ce que vous devez constater** : sur les probabilités hors échantillon du train, le seuil optimal est de **0,44** (gain moyen de 0,333 par fonds). Évalué une seule fois sur le test, il donne une précision de **0,760**, un rappel de **0,833** et un gain moyen de **0,335** (cohérent avec la validation), en ciblant **204 fonds sur 375**. L'AUC test du modèle retenu est de 0,891.

# Module 9 : Deep learning avec Keras, reconnaître des chiffres manuscrits

## Avant de coder : de quoi parle-t-on ?

### Le deep learning en bref

Jusqu'ici, nos modèles lisaient des **tableaux** (une ligne par fonds, une colonne par variable). Le **deep learning** (apprentissage profond) s'attaque à des données plus brutes : **images, sons, textes**. Il repose sur les **réseaux de neurones** : des empilements de **couches** de petits calculateurs (les neurones). Chaque couche transforme l'information de la précédente, et l'ensemble **apprend tout seul** les bons réglages à partir d'exemples.

### Et en gestion d'actifs ?

Les images ne sont pas le quotidien d'un gérant, mais les mêmes briques servent à de nombreux usages : lecture automatique de **documents scannés** (bulletins de souscription, chèques, factures), analyse de **textes** (actualités, rapports), ou prévision de **séries**. Nous prenons ici le cas d'école : **reconnaître des chiffres manuscrits**, car il montre chaque étape clairement. À retenir : sur des **données de type tableau** comme notre table de fonds, un modèle simple (régression logistique, boosting) reste très compétitif, comme l'a montré le module 3. Le deep learning brille surtout sur les données non structurées.

### Le jeu de données MNIST

**MNIST** est une collection de **70 000 images de chiffres manuscrits** (de 0 à 9) : **60 000 pour l'entraînement** et **10 000 pour le test**. Chaque image fait **28 × 28 pixels** en niveaux de gris : chaque pixel est un nombre de **0 (noir) à 255 (blanc)**.

### Les trois étapes de l'atelier

| Étape | Question | Ce que l'on fait |
|---|---|---|
| **1. Convertir l'image en vecteur** | un réseau de neurones classique ne sait pas lire une image : il lit une **liste de nombres** | on met l'image « à plat » (28 × 28 = 784 nombres) et on met les nombres entre 0 et 1 |
| **2. Entraîner le modèle** | comment le modèle apprend-il ? | on lui montre des milliers d'images avec leur bonne réponse, plusieurs fois, et il ajuste ses réglages pour se tromper moins |
| **3. Prédire** | comment l'utiliser sur une nouvelle image ? | on convertit l'image de la même façon, on obtient 10 probabilités (une par chiffre) et on prend la plus grande |

### Le vocabulaire du réseau de neurones

| Mot | Signification simple |
|---|---|
| **Pixel** | un point de l'image, un nombre entre 0 et 255 |
| **Vecteur** | une simple liste de nombres (ici 784 pixels à la suite) |
| **Couche (layer)** | une étape de calcul du réseau. `Dense` : chaque neurone regarde **toutes** les entrées |
| **Neurone** | un petit calculateur : il combine ses entrées avec des **poids** (des réglages appris) |
| **Poids / paramètres** | les réglages internes que le modèle ajuste pendant l'entraînement |
| **Activation** | une règle qui décide si un neurone « s'allume ». `relu` : laisse passer les valeurs positives ; `softmax` : transforme 10 scores en 10 **probabilités** dont la somme vaut 1 |
| **Perte (loss)** | une mesure de l'**erreur** du modèle : plus elle est basse, mieux c'est |
| **Optimiseur** | la méthode qui ajuste les poids pour réduire la perte (`RMSprop`, `adam`) |
| **Epoch** | un **passage complet** sur toutes les images d'entraînement |
| **Batch (lot)** | un petit paquet d'images (ex. 128) après lequel le modèle met ses poids à jour |
| **Validation** | une part des données mise de côté pendant l'entraînement pour **vérifier** qu'il généralise |
| **Accuracy** | la part d'images bien classées |

### Les bibliothèques

**TensorFlow** est le moteur de calcul ; **Keras** est son interface simple pour construire des réseaux en quelques lignes. Sur **Google Colab**, TensorFlow est déjà installé. En local : `pip install tensorflow`.

```python
import numpy as np                                        # NumPy : calcul sur des tableaux de nombres
import matplotlib.pyplot as plt                           # matplotlib : graphiques
from tensorflow import keras                              # Keras : l'interface pour construire des réseaux de neurones
from tensorflow.keras.datasets import mnist               # le jeu de données MNIST (téléchargé automatiquement)
from tensorflow.keras.models import Sequential            # un modèle en couches empilées les unes après les autres
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout   # les types de couches utilisés
from tensorflow.keras.optimizers import RMSprop           # l'optimiseur utilisé dans la première partie
from tensorflow.keras.utils import to_categorical         # transforme un chiffre (3) en vecteur de 10 cases [0,0,0,1,0,...]
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay    # matrice de confusion (voir module 1)

keras.utils.set_random_seed(42)                           # graine : mêmes résultats à chaque exécution (poids de départ, mélanges)
```

### Exercice 9.2 : charger MNIST et regarder une image

**Avant de coder.** `mnist.load_data()` télécharge les données et renvoie **deux paires** : (images d'entraînement, chiffres d'entraînement) et (images de test, chiffres de test). Les images sont des tableaux à **trois dimensions** : (nombre d'images, 28 lignes, 28 colonnes). Les chiffres sont des entiers de 0 à 9.

**Bon réflexe.** On garde les **données brutes** dans des variables dédiées (`x_train_img`, `y_train_int`) et on construit les versions préparées dans d'**autres** variables. Ainsi, relancer une cellule ne modifie jamais les données d'origine (voir l'exercice 9.5 sur ce piège).

1. Chargez les données et affichez leurs dimensions.
2. Affichez les valeurs minimale et maximale des pixels.
3. Affichez l'image n° 1234 avec son chiffre.

<details><summary>Correction</summary>

```python
(x_train_img, y_train_int), (x_test_img, y_test_int) = mnist.load_data()      # images brutes (28x28) et chiffres entiers

print("Images d'entraînement :", x_train_img.shape)          # (60000, 28, 28) : 60 000 images de 28 lignes x 28 colonnes
print("Chiffres d'entraînement :", y_train_int.shape)        # (60000,) : un chiffre par image
print("Images de test :", x_test_img.shape)                  # (10000, 28, 28)
print("Type des pixels :", x_train_img.dtype, "| min =", x_train_img.min(), "| max =", x_train_img.max())   # entiers de 0 à 255

numero = 1234                                                   # numéro de l'image à afficher
plt.imshow(x_train_img[numero], cmap="gray_r")                  # dessine la grille de 28x28 pixels (gray_r : chiffre sombre sur fond clair)
plt.title(f"Image n° {numero} : c'est un {y_train_int[numero]}")   # titre avec le chiffre réel
plt.axis("off")                                              # cache les axes
plt.show()                                                   # affiche
```

</details>

**Ce que vous devez constater** : 60 000 images de 28 × 28 pour l'entraînement et 10 000 pour le test, des pixels de type `uint8` allant de **0 à 255**. Le chiffre affiché correspond au titre.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.3 : étape 1, convertir l'image en vecteur

**Avant de coder.** Une image est une **grille** de nombres. Un réseau `Dense` attend une **liste** de nombres. Il faut donc « dérouler » la grille ligne après ligne : c'est l'**aplatissement** (`reshape`). Une image de 28 × 28 devient une liste de 28 × 28 = **784** nombres.

On ajoute une seconde opération : la **normalisation**. Les pixels vont de 0 à 255 ; les réseaux apprennent beaucoup mieux avec des nombres **entre 0 et 1**. On divise donc par 255.

| Opération | Avant | Après | Pourquoi |
|---|---|---|---|
| Aplatissement (`reshape`) | grille 28 × 28 | liste de 784 nombres | la couche `Dense` lit une liste |
| Conversion (`astype('float32')`) | entiers 0 à 255 | nombres décimaux | pour pouvoir diviser |
| Normalisation (`/ 255`) | 0 à 255 | 0 à 1 | apprentissage plus stable |

**D'abord, un mini exemple à la main** : une image de 4 × 4 pixels qui dessine un « 1 ».

1. Aplatissez et normalisez l'image-jouet de 4 × 4.
2. Appliquez la même transformation aux 60 000 images d'entraînement et aux 10 000 de test.
3. Vérifiez les dimensions et les valeurs minimale et maximale.

<details><summary>Correction</summary>

```python
# ---- Mini exemple : une image-jouet de 4 x 4 pixels (un « 1 »)
jouet = np.array([[  0,   0, 255,   0],
                  [  0, 255, 255,   0],
                  [  0,   0, 255,   0],
                  [  0, 255, 255, 255]])
print("Image-jouet :", jouet.shape)                          # (4, 4) : une grille
vecteur_jouet = jouet.reshape(16)                            # reshape : on déroule la grille ligne après ligne en une liste de 16 nombres
print("Vecteur aplati :", vecteur_jouet)                     # [0 0 255 0 0 255 255 0 ...]
print("Normalisé :", (vecteur_jouet / 255).round(2))         # valeurs entre 0 et 1

# ---- Les vraies images MNIST
x_train = x_train_img.reshape(60000, 784).astype("float32") / 255    # 60 000 images -> 60 000 lignes de 784 nombres, en décimaux, entre 0 et 1
x_test = x_test_img.reshape(10000, 784).astype("float32") / 255      # idem pour les 10 000 images de test

print("x_train :", x_train.shape, "| x_test :", x_test.shape)        # (60000, 784) et (10000, 784)
print("min =", x_train.min(), "| max =", x_train.max())              # 0.0 et 1.0
# Une ligne de x_train = une image dépliée. Les images brutes (x_train_img) restent intactes : on peut relancer la cellule sans danger.
```

</details>

**Ce que vous devez constater** : l'image-jouet de 4 × 4 devient un vecteur de **16 nombres**, puis des valeurs entre 0 et 1. Les images MNIST deviennent un tableau `(60000, 784)` pour l'entraînement et `(10000, 784)` pour le test, avec un minimum de **0,0** et un maximum de **1,0**. Chaque ligne du tableau est une image dépliée.

### Exercice 9.4 : les étiquettes, un chiffre devient 10 cases (one-hot)

**Avant de coder.** Le modèle va produire **10 probabilités** (une par chiffre de 0 à 9). Pour comparer sa réponse à la vérité, on représente aussi la bonne réponse sous forme de **10 cases** : toutes à 0 sauf celle du bon chiffre qui vaut 1. C'est le **one-hot encoding** (voir l'atelier 5). Par exemple, le chiffre 3 devient `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`.

`to_categorical(chiffres, 10)` fait cette transformation. Là encore, on construit de **nouvelles** variables à partir des chiffres entiers d'origine.

1. Transformez `y_train_int` et `y_test_int` en vecteurs de 10 cases.
2. Vérifiez la forme et regardez l'étiquette de l'image n° 1234.
3. Retrouvez le chiffre avec `argmax`.

<details><summary>Correction</summary>

```python
y_train = to_categorical(y_train_int, 10)                    # chaque chiffre devient une ligne de 10 cases (0 ou 1)
y_test = to_categorical(y_test_int, 10)

print("y_train :", y_train.shape, "| y_test :", y_test.shape)         # (60000, 10) et (10000, 10)
print("Chiffre n° 1234 :", y_train_int[1234])                         # le chiffre entier d'origine
print("Étiquette one-hot :", y_train[1234])                           # une seule case à 1
print("Retrouvé avec argmax :", y_train[1234].argmax())               # argmax : position de la plus grande valeur = le chiffre
# Alternative : garder les chiffres entiers et utiliser loss="sparse_categorical_crossentropy" à la compilation.
```

</details>

**Ce que vous devez constater** : les étiquettes ont maintenant la forme `(60000, 10)` et `(10000, 10)`. Chaque étiquette n'a qu'**une seule case à 1** (celle du bon chiffre) ; `argmax` retrouve le chiffre.

### Exercice 9.5 : le piège de la double préparation (sans TensorFlow)

**Avant de coder.** Dans un notebook, on relance souvent une cellule par réflexe. Or **certaines préparations ne sont pas répétables** :

- diviser par 255 **deux fois** donne des pixels entre 0 et 0,004 : l'image devient presque entièrement noire, et le modèle ne peut plus apprendre ;
- appliquer le one-hot **deux fois** transforme les étiquettes en tableaux à **trois dimensions** `(n, 10, 10)`, incompatibles avec le modèle.

Dans un notebook Keras analysé pour cet atelier, l'entraînement affichait **11 % d'accuracy** et une perte à **2,30**, et ce pendant les 10 epochs. Or 11 % est le niveau du **hasard** (1 chance sur 10) et 2,30 est la perte d'un modèle qui répond au hasard. Le modèle n'apprenait **rien** : les cellules de préparation avaient été exécutées plusieurs fois. Reproduisons le phénomène avec NumPy seul.

1. Divisez deux fois des pixels par 255 et observez les valeurs.
2. Appliquez deux fois un one-hot et observez la forme.
3. Notez la parade.

<details><summary>Correction</summary>

```python
# ---- 1) double normalisation
pixels = np.array([0, 128, 255], dtype="float32")            # trois pixels : noir, gris, blanc
une_fois = pixels / 255                                      # correct : 0, 0.50, 1
deux_fois = une_fois / 255                                   # la cellule a été relancée : tout devient minuscule
print("Une fois  :", une_fois.round(4))
print("Deux fois :", deux_fois.round(5), "-> l'image est quasiment noire")

# ---- 2) double one-hot (np.eye(10)[chiffres] se comporte comme to_categorical)
chiffres = np.array([3, 1, 4])                               # trois chiffres
une_fois_oh = np.eye(10)[chiffres]                           # forme (3, 10) : correct
print("One-hot une fois :", une_fois_oh.shape)
deux_fois_oh = np.eye(10)[une_fois_oh.astype(int)]           # on réapplique sur ce qui est déjà un one-hot
print("One-hot deux fois :", deux_fois_oh.shape)             # (3, 10, 10) : trois dimensions, inutilisable

# ---- 3) la parade : toujours repartir des données brutes (x_train_img, y_train_int), comme aux exercices 9.3 et 9.4
# Ainsi, relancer une cellule produit toujours le même résultat. Autre contrôle : après la préparation, vérifier
# x_train.max() == 1.0 et y_train.shape == (60000, 10) avant d'entraîner.
```

</details>

**Ce que vous devez constater** : diviser **deux fois** par 255 ramène un pixel blanc de 1 à **0,004** : l'image est quasi noire. Appliquer **deux fois** le one-hot donne une forme `(3, 10, 10)` au lieu de `(3, 10)`. Dans le notebook Keras fourni, une accuracy bloquée à **11 %** avec une perte de **2,30** sur 10 epochs était le symptôme d'un modèle qui n'apprend rien (le notebook lui-même signale un one-hot répété). **Parade** : repartir des données brutes à chaque préparation et contrôler `x_train.max()` et `y_train.shape` avant `fit`.

### Exercice 9.6 : construire le modèle

**Avant de coder.** On empile des **couches** avec `Sequential` :

| Couche | Rôle | Paramètres appris |
|---|---|---|
| `keras.Input(shape=(784,))` | indique la **forme de l'entrée** : 784 nombres | aucun |
| `Dense(512, activation='relu')` | 512 neurones, chacun regarde les 784 pixels et combine leurs valeurs ; `relu` laisse passer les valeurs positives | 784 × 512 + 512 = **401 920** |
| `Dense(10, activation='softmax')` | 10 neurones, un par chiffre ; `softmax` transforme les scores en **10 probabilités** dont la somme vaut 1 | 512 × 10 + 10 = **5 130** |

Les **paramètres** sont les réglages que l'entraînement va ajuster : 401 920 + 5 130 = **407 050**. `model.summary()` résume l'architecture.

Construisez le modèle et affichez son résumé.

<details><summary>Correction</summary>

```python
model = Sequential([                                          # un modèle = une pile de couches
    keras.Input(shape=(784,)),                                # entrée : une image aplatie de 784 nombres
    Dense(512, activation="relu"),                            # couche cachée : 512 neurones avec activation relu
    Dense(10, activation="softmax"),                          # couche de sortie : 10 probabilités (une par chiffre)
])
model.summary()                                               # tableau récapitulatif : couches, formes de sortie, nombre de paramètres
# Lecture : Dense 1 = 401 920 paramètres, Dense 2 = 5 130, total = 407 050.
```

</details>

**Ce que vous devez constater** : `summary()` affiche deux couches `Dense` : la première avec **401 920** paramètres (784 × 512 + 512), la seconde avec **5 130** (512 × 10 + 10), soit **407 050** paramètres au total (environ 1,55 Mo).

### Exercice 9.7 : compiler le modèle

**Avant de coder.** Avant d'entraîner, on indique **trois choses** au modèle avec `compile` :

| Réglage | Valeur | Signification |
|---|---|---|
| `loss` (perte) | `categorical_crossentropy` | la mesure d'erreur adaptée quand on classe parmi plusieurs catégories avec des étiquettes en one-hot |
| `optimizer` | `RMSprop()` | la méthode qui corrige les poids pour réduire l'erreur (`adam` est une alternative très courante) |
| `metrics` | `accuracy` | ce que l'on veut **suivre** et afficher : la part de bonnes réponses |

Compilez le modèle.

<details><summary>Correction</summary>

```python
model.compile(loss="categorical_crossentropy",                # mesure d'erreur pour une classification en plusieurs classes
              optimizer=RMSprop(),                            # méthode d'ajustement des poids
              metrics=["accuracy"])                           # indicateur suivi pendant l'entraînement : la part de bonnes réponses
# compile ne lance aucun calcul : il prépare seulement le modèle. L'apprentissage commence avec fit (exercice suivant).
```

</details>

### Exercice 9.8 : étape 2, entraîner le modèle

**Avant de coder.** `model.fit(images, étiquettes, ...)` lance l'**apprentissage**. Voici ce qui se passe, en mots :

1. le modèle prend un **lot** (batch) de 128 images et fait une prédiction ;
2. il compare avec les bonnes réponses et mesure son **erreur** (la perte) ;
3. l'optimiseur **ajuste légèrement les poids** pour réduire cette erreur ;
4. on passe au lot suivant, jusqu'à avoir vu **toutes** les images : c'est **une epoch** ;
5. on répète pendant 10 epochs.

| Paramètre | Valeur | Signification |
|---|---|---|
| `batch_size` | 128 | nombre d'images vues avant chaque ajustement des poids |
| `epochs` | 10 | nombre de passages complets sur les données d'entraînement |
| `validation_split` | 0,1 | **10 % des images d'entraînement sont mises de côté** pour vérifier, à chaque epoch, que le modèle généralise. On évite ainsi de toucher au jeu de test |

Avec 54 000 images d'entraînement et des lots de 128, chaque epoch compte **422 ajustements**. À chaque epoch, Keras affiche la perte et l'accuracy sur le train (`loss`, `accuracy`) et sur la validation (`val_loss`, `val_accuracy`).

Entraînez le modèle.

<details><summary>Correction</summary>

```python
history = model.fit(x_train, y_train,                         # images aplaties et étiquettes one-hot d'entraînement
                    batch_size=128,                           # 128 images par lot
                    epochs=10,                                # 10 passages complets
                    validation_split=0.1,                     # 10 % des données servent à la validation
                    verbose=2)                                # une ligne de suivi par epoch
# history contient l'historique de l'entraînement : history.history["accuracy"], ["val_accuracy"], ["loss"], ["val_loss"].
```

</details>

**Ce que vous devez constater** : à chaque epoch, la perte baisse et l'accuracy monte. Typiquement, l'accuracy d'entraînement dépasse **98 %** en fin d'entraînement et celle de validation se situe entre **97 % et 98 %**. Comparez avec les 11 % du notebook défectueux : c'est la preuve qu'une bonne préparation des données change tout.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.9 : lire les courbes d'apprentissage

**Avant de coder.** Les courbes de `history` répondent à deux questions :
- **le modèle apprend-il ?** La perte doit **baisser** et l'accuracy **monter** ;
- **généralise-t-il ?** Si l'accuracy d'entraînement continue de monter alors que celle de validation **stagne ou baisse**, c'est du **surapprentissage** (comme pour l'arbre du module 2).

Tracez la perte et l'accuracy du train et de la validation.

<details><summary>Correction</summary>

```python
h = history.history                                           # dictionnaire des mesures epoch par epoch
fig, axes = plt.subplots(1, 2, figsize=(11, 4))               # deux graphiques côte à côte

axes[0].plot(h["loss"], label="entraînement")                 # perte sur le train
axes[0].plot(h["val_loss"], label="validation")               # perte sur la validation
axes[0].set_title("Perte (plus bas = mieux)")                 # titre
axes[0].set_xlabel("Epoch")                                   # axe horizontal
axes[0].legend()                                              # légende

axes[1].plot(h["accuracy"], label="entraînement")             # accuracy sur le train
axes[1].plot(h["val_accuracy"], label="validation")           # accuracy sur la validation
axes[1].set_title("Accuracy (plus haut = mieux)")             # titre
axes[1].set_xlabel("Epoch")                                   # axe horizontal
axes[1].legend()                                              # légende
plt.tight_layout()                                            # marges
plt.show()                                                    # affiche
# Un écart qui se creuse entre entraînement et validation signale du surapprentissage.
```

</details>

**Ce que vous devez constater** : la perte d'entraînement continue de baisser et l'accuracy d'entraînement de monter (vers 99 %), alors que la validation **plafonne autour de 98 %**. Un petit écart apparaît : début de surapprentissage, que `Dropout` ou moins d'epochs peuvent limiter.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.10 : évaluer sur le jeu de test

**Avant de coder.** `model.evaluate(x_test, y_test)` mesure la perte et l'accuracy sur les **10 000 images de test**, jamais utilisées pendant l'entraînement : c'est la **vraie performance**. Comme pour tous les modèles de cet atelier, le test n'est regardé **qu'à la fin**.

<details><summary>Correction</summary>

```python
perte_test, acc_test = model.evaluate(x_test, y_test, verbose=0)          # perte et accuracy sur le test
print(f"Perte test : {perte_test:.4f} | accuracy test : {acc_test:.4f}")
print(f"Sur 10 000 images, environ {int(round((1 - acc_test) * 10000))} sont mal classées.")
```

</details>

**Ce que vous devez constater** : l'accuracy test est typiquement de **97,5 % à 98,5 %**, soit environ 150 à 250 images mal classées sur 10 000.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.11 : étape 3, prédire le chiffre d'une image

**Avant de coder.** Pour prédire, on suit **exactement la même préparation** que pour l'entraînement : image aplatie, pixels entre 0 et 1. Deux détails importants :

- `model.predict` attend un **lot** d'images, c'est-à-dire un tableau à **deux dimensions** `(nombre d'images, 784)`. Pour **une seule** image, on lui donne la forme `(1, 784)` avec `reshape(1, 784)` ;
- le résultat est un tableau de **10 probabilités** (une par chiffre). Le chiffre prédit est celui de **plus grande probabilité** : `argmax`.

1. Prédisez le chiffre de l'image de test n° 0.
2. Affichez les 10 probabilités et la **confiance** du modèle.
3. Affichez l'image avec la prédiction.

<details><summary>Correction</summary>

```python
i = 0                                                          # numéro de l'image de test
image_vecteur = x_test[i].reshape(1, 784)                      # une image = un lot de 1 ligne de 784 nombres
probabilites = model.predict(image_vecteur, verbose=0)         # tableau (1, 10) : une probabilité par chiffre
chiffre_predit = probabilites.argmax()                         # indice de la plus grande probabilité = chiffre prédit

print("Probabilités :", probabilites[0].round(3))              # les 10 probabilités (somme = 1)
print(f"Chiffre prédit : {chiffre_predit} (confiance {probabilites.max():.1%}) | chiffre réel : {y_test_int[i]}")

plt.imshow(x_test_img[i], cmap="gray_r")                       # l'image d'origine (28 x 28)
plt.title(f"Prédit : {chiffre_predit} | Réel : {y_test_int[i]}")   # titre
plt.axis("off")                                                # cache les axes
plt.show()                                                     # affiche
```

</details>

**Ce que vous devez constater** : le modèle renvoie **10 probabilités dont la somme vaut 1** ; le chiffre prédit est celui de la plus grande, avec une confiance typiquement proche de 100 % pour un chiffre bien formé. L'image n° 0 du jeu de test est un **7**.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.12 : prédire en lot et analyser les erreurs

**Avant de coder.** Prédire les 10 000 images **en une seule fois** est bien plus rapide qu'une boucle image par image. On compare ensuite les chiffres prédits aux chiffres réels pour repérer les **erreurs**. Piège à éviter : dans une boucle qui affiche une figure par erreur, on peut générer des centaines de graphiques et bloquer le notebook. On affiche donc **10 erreurs** dans **une seule figure**.

1. Prédisez tout le jeu de test en une fois.
2. Comptez les erreurs.
3. Affichez les 10 premières erreurs dans une grille.
4. Tracez la matrice de confusion : quels chiffres sont confondus ?

<details><summary>Correction</summary>

```python
probas_test = model.predict(x_test, verbose=0)                 # (10000, 10) : toutes les probabilités d'un coup
classes_predites = probas_test.argmax(axis=1)                  # chiffre prédit pour chaque image (argmax sur chaque ligne)
classes_reelles = y_test_int                                   # chiffres réels

erreurs = np.where(classes_predites != classes_reelles)[0]     # numéros des images mal classées
print("Nombre d'erreurs :", len(erreurs), "sur", len(classes_reelles))

fig, axes = plt.subplots(2, 5, figsize=(11, 5))                # une grille de 2 lignes x 5 colonnes
for ax, i in zip(axes.ravel(), erreurs[:10]):                  # on parcourt les 10 premières erreurs
    ax.imshow(x_test_img[i], cmap="gray_r")                    # l'image
    ax.set_title(f"Prédit {classes_predites[i]} / Réel {classes_reelles[i]}")   # prédiction et réalité
    ax.axis("off")                                             # cache les axes
plt.tight_layout()                                             # marges
plt.show()                                                     # affiche

ConfusionMatrixDisplay.from_predictions(classes_reelles, classes_predites, cmap="Blues", colorbar=False)   # matrice de confusion 10 x 10
plt.title("Matrice de confusion")                              # titre
plt.show()                                                     # affiche
# Lecture : la diagonale = bonnes réponses. Les cases hors diagonale montrent les confusions classiques
# (par exemple 4 et 9, 3 et 5, 7 et 2), souvent des chiffres que l'on peine aussi à lire à l'œil nu.
```

</details>

**Ce que vous devez constater** : environ 150 à 250 erreurs sur 10 000. La matrice de confusion a une **diagonale très chargée** ; les confusions les plus fréquentes concernent des chiffres qui se ressemblent (4 et 9, 3 et 5, 7 et 2).

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.13 : prédire votre propre image

**Avant de coder.** Pour tester une image **à vous** (photo ou dessin), il faut la mettre au **même format que MNIST** :

| Étape | Pourquoi |
|---|---|
| passer en **niveaux de gris** (`convert("L")`) | MNIST n'a qu'un canal (pas de couleur) |
| **redimensionner** en 28 × 28 | le modèle attend exactement 784 pixels |
| **inverser** si le chiffre est foncé sur fond clair | MNIST contient des chiffres **clairs sur fond noir** |
| **normaliser** entre 0 et 1 puis `reshape(1, 784)` | même préparation que l'entraînement |

On écrit une **fonction** réutilisable `image_vers_vecteur`. Pour la démonstration, on **dessine un « 7 »** par programme avec la bibliothèque Pillow (`PIL`), mais la fonction accepte n'importe quelle image : `Image.open("mon_chiffre.png")`.

<details><summary>Correction</summary>

```python
from PIL import Image, ImageDraw                              # Pillow : ouvrir, dessiner et transformer des images

def image_vers_vecteur(img):
    """Convertit une image PIL en vecteur (1, 784) au format MNIST."""
    img = img.convert("L")                                    # niveaux de gris (un seul canal)
    img = img.resize((28, 28))                                # taille 28 x 28
    pixels = np.array(img, dtype="float32")                   # image -> tableau (28, 28) de nombres
    if pixels.mean() > 127:                                   # fond plutôt clair : on inverse pour obtenir un chiffre clair sur fond noir
        pixels = 255 - pixels
    return (pixels / 255.0).reshape(1, 784)                   # normalisation puis mise à plat en un lot d'une image

# Démonstration : on dessine un « 7 » blanc sur fond noir (200 x 200 pixels)
mon_image = Image.new("L", (200, 200), color=0)               # image noire
ImageDraw.Draw(mon_image).line([(45, 45), (155, 45), (90, 165)], fill=255, width=18)   # un trait horizontal puis une diagonale : un « 7 »

vecteur = image_vers_vecteur(mon_image)                       # conversion
print("Vecteur :", vecteur.shape, "| min =", vecteur.min(), "| max =", round(float(vecteur.max()), 2))

proba = model.predict(vecteur, verbose=0)                     # prédiction
print(f"Chiffre prédit : {proba.argmax()} (confiance {proba.max():.1%})")

plt.imshow(vecteur.reshape(28, 28), cmap="gray_r")            # ce que « voit » le modèle : l'image 28 x 28
plt.title(f"Prédit : {proba.argmax()}")                       # titre
plt.axis("off")                                               # cache les axes
plt.show()                                                    # affiche
# Un dessin très différent des chiffres MNIST (épaisseur, centrage, style) peut être mal reconnu : le modèle
# n'a vu que des chiffres écrits au crayon, centrés dans leur cadre.
```

</details>

**Ce que vous devez constater** : le dessin est converti en un vecteur de forme **(1, 784)** avec des valeurs de **0,0 à 1,0**, puis le modèle donne un chiffre et sa confiance. Un dessin trop éloigné des chiffres MNIST (trait épais, chiffre non centré) peut être mal reconnu : le modèle ne connaît que ce qu'il a vu pendant l'entraînement.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.14 : sauvegarder et recharger le modèle

**Avant de coder.** Comme pour `joblib` avec scikit-learn, on sauvegarde le modèle entraîné dans un fichier (`.keras`) pour le **réutiliser sans réentraîner**. `keras.models.load_model` le relit.

<details><summary>Correction</summary>

```python
model.save("modele_mnist_dense.keras")                         # sauvegarde de l'architecture et des poids appris
recharge = keras.models.load_model("modele_mnist_dense.keras") # rechargement

p1 = model.predict(x_test[:100], verbose=0)                    # prédictions du modèle d'origine
p2 = recharge.predict(x_test[:100], verbose=0)                 # prédictions du modèle rechargé
print("Mêmes prédictions :", np.allclose(p1, p2))              # True : le modèle rechargé est identique
```

</details>

**Ce que vous devez constater** : le modèle rechargé donne **exactement les mêmes prédictions** (`True`) : on peut le réutiliser sans réentraîner.

### Exercice 9.15 : aller plus loin, le réseau convolutif (CNN)

**Avant de coder.** Aplatir l'image fait **perdre sa structure** : le modèle ne sait plus que deux pixels sont voisins. Un **réseau convolutif** (CNN) garde l'image en **grille** et cherche des **motifs locaux** (un trait, une courbe, un angle) avec de petits filtres glissés sur l'image.

| Couche | Rôle en mots simples |
|---|---|
| `Conv2D(32, (3, 3))` | 32 petits filtres de 3 × 3 pixels balayent l'image et repèrent des motifs simples (traits, bords) |
| `MaxPooling2D((2, 2))` | **résume** l'image en gardant la valeur maximale de chaque carré de 2 × 2 : on divise la taille par 2 |
| `Conv2D(64, (3, 3))` | 64 filtres cherchent des motifs plus complexes à partir des précédents |
| `Flatten()` | déroule le résultat en une liste (seulement **à la fin**) |
| `Dropout(0.5)` | éteint au hasard la moitié des neurones à chaque lot pendant l'entraînement : cela **limite le surapprentissage** |
| `Dense(128)` puis `Dense(10, softmax)` | décision finale parmi les 10 chiffres |

**Préparation.** Les images ne sont plus aplaties : on leur ajoute simplement un **canal** (`28, 28, 1`, le « 1 » signifie « un seul canal gris »). Le CNN compte **225 034 paramètres**, moins que le modèle Dense (407 050), mais plus adaptés aux images.

Entraînez le CNN (5 epochs) et comparez avec le modèle Dense.

<details><summary>Correction</summary>

```python
x_train_cnn = x_train_img.reshape(60000, 28, 28, 1).astype("float32") / 255   # on garde la grille 28x28 et on ajoute un canal : (60000, 28, 28, 1)
x_test_cnn = x_test_img.reshape(10000, 28, 28, 1).astype("float32") / 255

cnn = Sequential([
    keras.Input(shape=(28, 28, 1)),                           # entrée : une image 28 x 28 à un canal
    Conv2D(32, (3, 3), activation="relu"),                    # 32 filtres 3x3 : détecte des motifs simples
    MaxPooling2D(pool_size=(2, 2)),                           # résume : taille divisée par 2
    Conv2D(64, (3, 3), activation="relu"),                    # 64 filtres : motifs plus complexes
    MaxPooling2D(pool_size=(2, 2)),                           # résume à nouveau
    Flatten(),                                                # déroule en une liste (1 600 nombres)
    Dropout(0.5),                                             # éteint la moitié des neurones au hasard (anti-surapprentissage)
    Dense(128, activation="relu"),                            # couche de décision
    Dense(10, activation="softmax"),                          # 10 probabilités
])
cnn.summary()                                                 # total : 225 034 paramètres

cnn.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])   # optimiseur adam
cnn.fit(x_train_cnn, y_train, batch_size=128, epochs=5, validation_split=0.1, verbose=2)   # entraînement

perte_cnn, acc_cnn = cnn.evaluate(x_test_cnn, y_test, verbose=0)     # évaluation sur le test
print(f"Dense : accuracy test {acc_test:.4f} ({model.count_params():,} paramètres)")
print(f"CNN   : accuracy test {acc_cnn:.4f} ({cnn.count_params():,} paramètres)")
```

</details>

**Ce que vous devez constater** : `summary()` affiche **225 034 paramètres** pour le CNN (contre 407 050 pour le modèle Dense). Typiquement, le CNN atteint environ **99 %** d'accuracy test après seulement 5 epochs, contre environ 98 % pour le modèle Dense : moins de paramètres, de meilleurs résultats, parce qu'il exploite la structure de l'image.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

### Exercice 9.16 : mini-projet, rapport de comparaison

**Contexte.** Votre responsable veut savoir si le passage au réseau convolutif **vaut le coup** par rapport au modèle simple.

**Livrable** : un tableau comparant les deux modèles (nombre de paramètres, accuracy test, nombre d'erreurs) et la liste des chiffres les plus souvent mal classés par le CNN, puis **3 lignes de recommandation**.

**Grille** : tableau correct /5, analyse des erreurs /5, recommandation argumentée /5, lisibilité /3.

<details><summary>Correction</summary>

```python
import pandas as pd                                           # pandas : tableau de résultats

classes_cnn = cnn.predict(x_test_cnn, verbose=0).argmax(axis=1)         # chiffres prédits par le CNN
erreurs_dense = int((classes_predites != y_test_int).sum())             # nombre d'erreurs du modèle Dense
erreurs_cnn = int((classes_cnn != y_test_int).sum())                    # nombre d'erreurs du CNN

rapport = pd.DataFrame({
    "parametres": [model.count_params(), cnn.count_params()],
    "accuracy_test": [acc_test, acc_cnn],
    "erreurs_sur_10000": [erreurs_dense, erreurs_cnn],
}, index=["Dense (MLP)", "CNN"]).round(4)
print(rapport)

mal_classes = pd.Series(y_test_int[classes_cnn != y_test_int]).value_counts().head(3)    # chiffres réels les plus souvent mal classés
print("Chiffres les plus souvent mal classés par le CNN :", mal_classes.to_dict())
rapport.to_csv("comparaison_dense_cnn.csv")                             # export
# Recommandation : le CNN réduit sensiblement les erreurs avec moins de paramètres, au prix d'un entraînement un peu plus long.
# Pour des images, il est préférable. Les erreurs restantes concernent des chiffres ambigus.
# Pour des données de type tableau (notre table de fonds), un modèle simple reste plus approprié : à ne pas généraliser.
```

</details>

**Ce que vous devez constater** : le tableau montre que le CNN a **moins de paramètres** et **moins d'erreurs** (typiquement 80 à 120 contre 150 à 250 pour le modèle Dense). Les erreurs restantes concernent surtout des chiffres ambigus. Pour des images, le CNN est le bon choix ; pour la table de fonds de cet atelier, un modèle simple reste préférable.

*Valeurs typiques : TensorFlow n'était pas disponible dans l'environnement où cet atelier a été préparé, ces ordres de grandeur sont ceux que l'on obtient habituellement avec cette architecture sur MNIST. Vos chiffres exacts varieront légèrement d'une exécution à l'autre.*

## À retenir (module 9)

- **Image → vecteur** : aplatir (`reshape`), convertir en décimaux, **diviser par 255**. La même préparation s'applique à l'entraînement **et** à la prédiction.
- **Entraîner** : `compile` (perte, optimiseur, métrique) puis `fit` (lots, epochs, validation). On surveille les courbes pour détecter le surapprentissage.
- **Prédire** : `predict` renvoie **une probabilité par classe**, `argmax` donne la classe. Une seule image doit avoir la forme `(1, 784)`.
- **Éviter les pièges** : ne jamais refaire une préparation sur des variables déjà préparées ; garder les données brutes ; vérifier les dimensions avant d'entraîner ; ne pas afficher des centaines de figures.
- Le **deep learning** est puissant sur les **images, textes, sons** ; sur un tableau de fonds, boosting et régression logistique restent des références.

# Module 10 : QCM de validation

1. Pourquoi commencer par une baseline ? a) pour aller plus vite b) pour savoir si le modèle apprend mieux que le hasard ou la moyenne c) pour supprimer des variables d) pour régler les hyperparamètres
2. Dans une matrice de confusion `[[VN, FP], [FN, VP]]`, le rappel vaut : a) VP / (VP + FP) b) VP / (VP + FN) c) VN / (VN + FP) d) (VP + VN) / total
3. Une AUC de 0,5 signifie : a) un modèle parfait b) un classement au hasard c) 50 % d'erreurs sur les positifs d) un modèle inversé
4. Un arbre très profond avec AUC train = 1,0 et validation = 0,7 : a) sous-apprentissage b) surapprentissage c) modèle optimal d) fuite de cible
5. Quels modèles nécessitent une standardisation ? a) forêt aléatoire b) gradient boosting c) KNN et régression logistique d) arbre de décision
6. Pourquoi mettre le pré-traitement dans le `Pipeline` pour la validation croisée ? a) pour accélérer b) pour éviter la fuite de données entre plis c) pour supprimer les NaN d) pour changer le seuil
7. Un R² proche de 0 en régression signifie : a) un modèle parfait b) pas mieux que prédire la moyenne c) des résidus nuls d) un surapprentissage
8. Le score de silhouette sert à : a) évaluer un modèle supervisé b) évaluer la séparation des clusters c) mesurer la corrélation d) régler le seuil
9. Pourquoi ne pas régler le seuil sur le jeu de test ? a) c'est interdit par scikit-learn b) cela rendrait l'évaluation finale optimiste c) le test est trop petit d) le seuil n'a pas d'effet
10. Que sauvegarde `joblib.dump(pipeline, ...)` ? a) uniquement le modèle b) le pré-traitement et le modèle c) seulement les données d) seulement les métriques
11. Pour qu'un réseau `Dense` lise une image de 28 × 28 pixels, on : a) la transforme en une liste de 784 nombres (aplatissement) b) la convertit en texte c) la fait pivoter d) supprime les pixels clairs
12. Pourquoi diviser les pixels par 255 ? a) pour compresser le fichier b) pour avoir des valeurs entre 0 et 1, plus faciles à apprendre c) pour inverser les couleurs d) pour supprimer le bruit
13. Que représente une **epoch** ? a) un neurone b) un passage complet sur les données d'entraînement c) une image d) une probabilité
14. La couche `softmax` en sortie sert à : a) aplatir l'image b) produire une probabilité par classe, dont la somme vaut 1 c) supprimer des neurones d) normaliser les pixels
15. Une accuracy de 11 % sur 10 classes pendant tout l'entraînement indique : a) un excellent modèle b) un modèle qui répond au hasard : il faut vérifier la préparation des données c) un modèle trop complexe d) un problème d'affichage

<details><summary>Correction</summary>

**Corrigé** : 1-b, 2-b, 3-b, 4-b, 5-c, 6-b, 7-b, 8-b, 9-b, 10-b, 11-a, 12-b, 13-b, 14-b, 15-b.

</details>

## Bonnes pratiques

- Toujours une baseline, un jeu de test isolé et une validation croisée stratifiée.
- Mettre pré-traitement, sélection de variables et modèle dans un seul `Pipeline`.
- Choisir la métrique selon le coût des erreurs : ne pas se limiter à l'accuracy.
- Comparer les modèles avec l'écart-type de la validation croisée, pas seulement la moyenne.
- Régler les hyperparamètres sur le train uniquement, évaluer le test une seule fois.
- Expliquer le modèle (importance, dépendance partielle) avant de le présenter à un comité.
- En finance de marché, valider dans le temps (`TimeSeriesSplit`) pour ne jamais entraîner sur le futur.
- Documenter le modèle (fiche), versionner les librairies, suivre la dérive en production.
- En deep learning : garder les données brutes intactes, vérifier les dimensions, surveiller les courbes d'apprentissage.

## Extensions possibles

- XGBoost, LightGBM ou CatBoost pour le boosting.
- Calibration des probabilités (`CalibratedClassifierCV`).
- Déséquilibre de classes (`class_weight`, rééchantillonnage).
- Explications locales avec SHAP.
- Validation temporelle avec `TimeSeriesSplit` sur des historiques de VL.
- Suivi des expériences avec MLflow.
- Deep learning : augmentation de données, réseaux récurrents (séries), traitement de texte.
