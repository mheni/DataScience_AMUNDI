# Atelier 7 : Le Machine Learning au service du gérant d'actifs

**Public** : participants gérants d'actifs (asset managers), sans prérequis en mathématiques ni en Machine Learning
**Durée** : 1 journée (environ 6 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : bases de Python et de pandas (ateliers précédents)

**Fil rouge** : à chaque étape, vous répondez à une question que se pose un gérant : *de combien mon fonds suit-il son indice ? Qu'est-ce qui fait collecter un fonds ? Quelle taille de fonds est la plus performante ? Mes fonds se regroupent-ils en familles ?*

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. L'atelier ne contient **aucune formule** : l'objectif est de comprendre **ce que fait chaque modèle, à quoi il sert, comment juger s'il est fiable et quelles précautions prendre**.

## Le fil de la journée

| Partie | Famille | Modèle | Question du gérant | Durée |
|---|---|---|---|---|
| 1 | Prédire un nombre | Régression linéaire simple | De combien mon fonds suit-il son indice ? | 60 min |
| 2 | Prédire un nombre | Régression linéaire multiple | Qu'est-ce qui explique la collecte ? | 50 min |
| 3 | Prédire un nombre | Régression polynomiale | Existe-t-il une taille de fonds idéale ? | 50 min |
| 4 | Prédire une catégorie | Arbre de décision | Ce fonds va-t-il collecter ? | 80 min |
| 5 | Trouver des groupes | K-Means | Mes fonds forment-ils des familles ? | 70 min |
| 6 | Mise en pratique | Réutiliser un modèle, mini-projet | | 30 min |
| 7 | Bilan | QCM | | 15 min |

## Objectifs pédagogiques

À la fin de la journée, vous saurez :

1. Reconnaître les **trois grandes familles** de questions : prédire un nombre, prédire une catégorie, trouver des groupes.
2. Expliquer **en langage simple** comment fonctionnent une régression, un arbre de décision et K-Means, et **à quoi ils servent** dans votre métier.
3. Entraîner chaque modèle avec Python et **lire ses résultats**.
4. **Juger la fiabilité** d'un modèle avec les bons indicateurs.
5. Repérer le piège du **surapprentissage** : un modèle qui récite le passé au lieu de comprendre.
6. Savoir quelles **précautions** prendre avant de s'appuyer sur un modèle pour une décision.

## Les trois familles de questions

| Famille | Idée | Exemple en gestion d'actifs | Modèle de l'atelier |
|---|---|---|---|
| **Prédire un nombre** (régression) | estimer une valeur chiffrée | la collecte nette attendue d'un fonds, en M€ | régressions linéaire et polynomiale |
| **Prédire une catégorie** (classification) | répondre par oui/non ou par une classe | ce fonds va-t-il collecter ? | arbre de décision |
| **Trouver des groupes** (clustering) | regrouper ce qui se ressemble, sans réponse préétablie | familles de fonds au profil proche | K-Means |

Les deux premières familles sont dites **supervisées** : le modèle apprend à partir d'exemples dont on connaît le résultat. La troisième est **non supervisée** : personne ne dit au modèle quels sont les groupes.

## Vocabulaire à connaître

| Terme | Signification | Exemple |
|---|---|---|
| Variables explicatives | les informations que le modèle utilise | performance, frais, note ESG |
| Variable cible | ce que l'on cherche à prédire | collecte nette du fonds |
| Entraîner un modèle | le laisser apprendre sur des exemples passés | `modele.fit(X, y)` |
| Prédire | utiliser le modèle sur un cas nouveau | `modele.predict(nouveau_fonds)` |
| Jeu d'entraînement / jeu de test | données pour apprendre / données mises de côté pour juger honnêtement | 75 % / 25 % |
| Sous-apprentissage | modèle trop simple, il rate une structure évidente | une droite sur une courbe |
| Surapprentissage | modèle qui récite le passé, y compris le hasard | brillant sur le passé, décevant sur de nouveaux fonds |

## Comment travailler

Chaque partie suit le même rythme : **1)** à quoi sert le modèle, **2)** comment il fonctionne en quelques phrases, **3)** un exemple et des exercices « À vous de jouer », **4)** comment juger le résultat, **5)** les précautions à prendre.

## Mise en place

Nous chargeons les outils de l'atelier. La **graine aléatoire** garantit que tous les participants obtiennent exactement les mêmes données et les mêmes résultats.

```python
import numpy as np                  # nombres et tirages aléatoires
import pandas as pd                 # tableaux de données
import matplotlib.pyplot as plt     # graphiques
import joblib                       # sauvegarde de modèles

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.cluster import KMeans
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             silhouette_score, adjusted_rand_score)

rng = np.random.default_rng(42)     # générateur aléatoire reproductible
```

# Partie 1 : La régression linéaire simple

## À quoi ça sert ?

Quand on pense qu'une grandeur dépend d'une autre, la régression linéaire **mesure cette relation et permet de s'en servir pour faire des estimations**. En gestion d'actifs, c'est l'outil de base pour :

- mesurer la **sensibilité d'un fonds à son indice** (le fameux **bêta**) ;
- estimer le rendement « propre » du fonds quand l'indice ne bouge pas (l'**alpha**) ;
- prévoir une valeur chiffrée à partir d'une autre (exemple : la collecte selon la performance).

## Comment ça marche ?

On place chaque observation sur un graphique : en abscisse le rendement de l'indice, en ordonnée celui du fonds. Le modèle **trace la droite qui passe le plus près possible de l'ensemble des points**. Deux chiffres résument cette droite :

- la **pente** : de combien le fonds bouge, en moyenne, quand l'indice bouge de 1 point. C'est le **bêta**.
- le **point de départ** : le rendement du fonds quand l'indice est à 0. C'est l'**alpha**.

Une fois la droite connue, on peut **prédire** : « si l'indice perd 5 %, le fonds devrait perdre environ... ».

## Notre cas

Nous disposons de 120 rendements mensuels (en %) d'un fonds actions et de son indice de référence.

```python
# 120 rendements mensuels (en %) de l'indice de référence
rend_indice = rng.normal(0.5, 4.0, 120)

# Le fonds suit l'indice (bêta de 0,9, alpha de 0,1 %) avec un peu de bruit qui lui est propre
rend_fonds = 0.1 + 0.9 * rend_indice + rng.normal(0, 1.0, 120)

plt.scatter(rend_indice, rend_fonds)
plt.xlabel("Rendement mensuel de l'indice (%)")
plt.ylabel("Rendement mensuel du fonds (%)")
plt.title("Un fonds et son indice")
plt.show()
```

### Exercice 1.1 : entraîner le modèle et lire bêta et alpha

Le modèle attend les variables explicatives sous forme de tableau à 2 dimensions : utilisez `.reshape(-1, 1)` sur le rendement de l'indice.

1. Créez un `LinearRegression()` et entraînez-le avec `.fit(X, y)`.
2. Affichez la pente (`coef_[0]`) et le point de départ (`intercept_`).
3. Interprétez ces deux chiffres comme un gérant.

<details><summary>Correction</summary>

```python
X = rend_indice.reshape(-1, 1)         # 120 lignes, 1 colonne
y = rend_fonds

modele = LinearRegression()            # on crée le modèle (encore vide)
modele.fit(X, y)                       # il apprend : il trouve la droite la plus proche des points

print("Bêta (pente)      :", round(modele.coef_[0], 2))
print("Alpha (point de départ) :", round(modele.intercept_, 2), "%")
# Bêta d'environ 0,86 : quand l'indice gagne 1 %, le fonds gagne en moyenne 0,86 %. Il est un peu moins « nerveux » que l'indice.
# Alpha d'environ 0,08 % par mois : léger surplus de rendement quand l'indice est stable.
```

</details>

### Exercice 1.2 : prédire et visualiser

1. Estimez le rendement du fonds si l'indice perd 5 % (`modele.predict([[-5]])`).
2. Calculez la prédiction pour tous les mois et tracez la droite en rouge sur le nuage de points.

<details><summary>Correction</summary>

```python
print("Si l'indice perd 5 %, le fonds perd environ :", round(modele.predict([[-5]])[0], 2), "%")

y_pred = modele.predict(X)             # une prédiction par mois

plt.scatter(rend_indice, rend_fonds, label="Données réelles")
plt.plot(rend_indice, y_pred, color="red", label="Droite du modèle")
plt.xlabel("Rendement de l'indice (%)")
plt.ylabel("Rendement du fonds (%)")
plt.legend()
plt.title("Régression linéaire simple")
plt.show()
```

</details>

## Comment juger si le modèle est fiable ?

Un modèle donne toujours une réponse. La vraie question est : **peut-on lui faire confiance ?** Trois indicateurs pour une prédiction chiffrée :

| Indicateur | Ce qu'il dit, en clair | Comment le lire |
|---|---|---|
| **R²** | la part des variations du fonds que le modèle explique | entre 0 et 1. Proche de 1 : le modèle explique presque tout. Proche de 0 : il ne fait pas mieux que prédire toujours la moyenne |
| **MAE** (erreur moyenne) | de combien le modèle se trompe en moyenne | **dans l'unité de ce qu'on prédit** (ici, des points de rendement mensuel) : la plus parlante pour un gérant |
| **RMSE** | comme la MAE, mais pénalise davantage les grosses erreurs | toujours un peu supérieure à la MAE ; un grand écart entre les deux signale quelques erreurs importantes |

On regarde aussi les **résidus** : ce sont les écarts entre la réalité et la prédiction du modèle. Un bon modèle laisse des écarts **petits, de part et d'autre de zéro, sans motif apparent**.

### Exercice 1.3 : calculer et lire les indicateurs

Calculez R², MAE et RMSE avec `r2_score`, `mean_absolute_error` et `mean_squared_error` (pour le RMSE : `np.sqrt(mean_squared_error(...))`). Commentez-les en une phrase chacun.

<details><summary>Correction</summary>

```python
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
print(f"R² = {r2:.2f} | MAE = {mae:.2f} point | RMSE = {rmse:.2f} point")
# R² d'environ 0,88 : l'indice explique près de 90 % des variations mensuelles du fonds.
# MAE d'environ 0,8 : en moyenne, la prédiction se trompe de moins d'un point de rendement mensuel.
# RMSE légèrement supérieure à la MAE : pas de très grosses erreurs isolées.
```

</details>

### Exercice 1.4 : regarder les résidus

1. Tracez le nuage et la droite, avec des traits verticaux entre chaque point et la droite pour visualiser les écarts (`plt.vlines`).
2. Tracez l'histogramme des résidus. Est-il centré sur zéro ?

<details><summary>Correction</summary>

```python
residus = y - y_pred                                   # écart entre le réel et la prédiction

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].scatter(rend_indice, rend_fonds, s=12)
axes[0].plot(np.sort(rend_indice), modele.predict(np.sort(rend_indice).reshape(-1, 1)), color="red")
axes[0].vlines(rend_indice, y_pred, rend_fonds, color="gray", alpha=0.4)     # les écarts du modèle
axes[0].set_title("Les traits gris sont les écarts du modèle")
axes[1].hist(residus, bins=20)
axes[1].set_title("Histogramme des écarts")
plt.tight_layout()
plt.show()
# Les écarts sont centrés sur zéro et répartis de façon symétrique : la droite est un bon modèle ici.
# Un motif en courbe ou des écarts de plus en plus grands signaleraient un modèle inadapté.
```

</details>

## Le piège : juger sur le passé qui a servi à apprendre

Si l'on mesure la qualité sur **les mêmes données** que celles de l'entraînement, le résultat est flatteur. C'est comme évaluer un analyste sur des cas dont il connaît déjà la réponse. On **met de côté une partie des données** (le jeu de test) que le modèle ne voit jamais pendant l'apprentissage.

### Exercice 1.5 : l'évaluation honnête

1. Séparez les données : 75 % pour l'entraînement, 25 % pour le test (`train_test_split`, `random_state=42`).
2. Entraînez le modèle sur l'entraînement uniquement.
3. Comparez R² et erreur moyenne sur l'entraînement et sur le test. Que concluez-vous ?

<details><summary>Correction</summary>

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

modele = LinearRegression().fit(X_train, y_train)      # il n'a jamais vu les données de test

for nom, Xe, ye in [("entraînement", X_train, y_train), ("test", X_test, y_test)]:
    p = modele.predict(Xe)
    print(f"{nom:13s} R² = {r2_score(ye, p):.2f} | erreur moyenne = {mean_absolute_error(ye, p):.2f} point")
# Résultats proches : le modèle fonctionne aussi bien sur des mois qu'il n'a jamais vus.
# Un très bon score à l'entraînement et un mauvais score au test révélerait un surapprentissage.
```

</details>

## À retenir (partie 1)

- **Utilité** : mesurer la sensibilité d'un fonds à son indice (bêta, alpha) et estimer une valeur chiffrée.
- **Fonctionnement** : le modèle trace la droite qui passe au plus près de tous les points.
- **Fiabilité** : R² (part expliquée), erreur moyenne (en unité parlante), résidus (sans motif), et **toujours un jeu de test**.
- **Précaution** : une relation passée n'est pas une garantie pour l'avenir ; le bêta d'un fonds évolue dans le temps.

# Partie 2 : La régression linéaire multiple

## À quoi ça sert ?

Un phénomène dépend rarement d'une seule cause. La régression multiple **combine plusieurs variables explicatives** et mesure le poids de chacune, par exemple pour comprendre **ce qui fait collecter un fonds** : sa performance, ses frais, sa qualité ESG...

## Comment ça marche ?

C'est le même principe qu'en partie 1, avec plusieurs variables à la fois. Le modèle attribue à chaque variable un **coefficient** qui dit : « quand cette variable augmente d'une unité, la valeur prédite varie de tant, **les autres variables restant identiques** ». Cette dernière précaution est essentielle : on isole l'effet de chaque facteur.

## Notre cas

On veut expliquer la **collecte nette** (en M€) de 300 fonds avec : la performance sur un an, les frais de gestion et la note ESG (de 1 à 7, 7 étant la meilleure).

```python
n = 300
fonds = pd.DataFrame({
    "perf_1a_pct": rng.normal(5, 4, n),                         # performance sur 1 an (%)
    "frais_pct": np.clip(rng.normal(1.0, 0.3, n), 0.1, None),   # frais de gestion (%)
    "esg_score": np.clip(rng.normal(4, 1.5, n), 1, 7),          # note ESG de 1 à 7
    "volatilite_pct": np.abs(rng.normal(9, 5, n)),              # volatilité (%), utilisée plus loin
})
# Collecte nette : la performance et l'ESG attirent, les frais éloignent
fonds["flux_net_meur"] = (8 * (fonds["perf_1a_pct"] - 5) - 60 * (fonds["frais_pct"] - 1)
                          + 10 * (fonds["esg_score"] - 4) + rng.normal(0, 20, n))
print(fonds.describe().round(2))
```

### Exercice 2.1 : entraîner et interpréter les coefficients

1. Séparez les variables explicatives (`perf_1a_pct`, `frais_pct`, `esg_score`) de la cible (`flux_net_meur`).
2. Découpez en entraînement (75 %) et test (25 %).
3. Entraînez une `LinearRegression` et affichez chaque coefficient avec le nom de sa variable.
4. Interprétez chaque coefficient par une phrase.

<details><summary>Correction</summary>

```python
variables = ["perf_1a_pct", "frais_pct", "esg_score"]
X = fonds[variables]
y = fonds["flux_net_meur"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

modele = LinearRegression().fit(X_train, y_train)

for nom, coef in zip(variables, modele.coef_):
    print(f"{nom:12s} : {coef:8.1f}")
# perf_1a_pct : environ +8 M EUR de collecte par point de performance supplémentaire.
# frais_pct   : environ -62 M EUR par point de frais en plus : les frais freinent nettement la collecte.
# esg_score   : environ +11 M EUR par point de note ESG.
# Chaque lecture suppose que les deux autres variables restent identiques.
```

</details>

### Exercice 2.2 : le modèle apporte-t-il quelque chose ?

1. Calculez R² et erreur moyenne sur le **test**.
2. Comparez avec une **référence naïve** : toujours prédire la collecte moyenne de l'entraînement. Pourquoi cette comparaison est-elle indispensable ?

<details><summary>Correction</summary>

```python
y_pred = modele.predict(X_test)
print(f"Modèle   : R² = {r2_score(y_test, y_pred):.2f} | erreur moyenne = {mean_absolute_error(y_test, y_pred):.1f} M EUR")

y_naif = np.full(len(y_test), y_train.mean())              # même réponse pour tous les fonds : la moyenne
print(f"Référence : R² = {r2_score(y_test, y_naif):.2f} | erreur moyenne = {mean_absolute_error(y_test, y_naif):.1f} M EUR")
# Un modèle n'a de valeur que s'il bat nettement ce que l'on ferait sans lui.
# Ici l'erreur moyenne passe de 36 à 15 M EUR : le modèle apporte une vraie information.
```

</details>

### Exercice 2.3 : quelle variable pèse le plus ?

Les coefficients ne sont pas comparables entre eux, car les variables ne sont pas exprimées dans la même unité. On les met à la même échelle avec `StandardScaler` dans un `Pipeline`, puis on compare les coefficients.

<details><summary>Correction</summary>

```python
pipe = Pipeline([("echelle", StandardScaler()),       # met toutes les variables sur la même échelle
                 ("reg", LinearRegression())])
pipe.fit(X_train, y_train)

poids = pd.Series(pipe.named_steps["reg"].coef_, index=variables)
print(poids.round(1))
# Une fois à la même échelle, la performance est la variable la plus influente (environ +34),
# devant les frais (environ -18) et l'ESG (environ +15). Les prédictions du modèle ne changent pas :
# seule la lecture des coefficients devient comparable.
```

</details>

### Exercice 2.4 : la validation croisée

Un seul découpage entraînement/test dépend un peu du hasard. La **validation croisée** refait l'évaluation 5 fois, sur 5 découpages différents. Utilisez `cross_val_score(pipe, X, y, cv=5, scoring="r2")`. Les 5 résultats sont-ils proches ?

<details><summary>Correction</summary>

```python
scores = cross_val_score(pipe, X, y, cv=5, scoring="r2")
print("R² des 5 essais :", scores.round(2))
print(f"Moyenne = {scores.mean():.2f} | écart entre essais = {scores.std():.2f}")
# Des résultats proches d'un essai à l'autre : le modèle est stable et le résultat ne dépend pas d'un tirage chanceux.
```

</details>

## À retenir (partie 2)

- **Utilité** : comprendre le poids de chaque facteur dans un phénomène (collecte, performance, risque).
- **Fonctionnement** : un coefficient par variable, qui isole l'effet de chacune « toutes choses égales par ailleurs ».
- **Fiabilité** : se comparer à une **référence naïve**, mettre les variables à la même échelle pour les comparer, vérifier la **stabilité** par validation croisée.
- **Précaution** : une relation statistique n'est pas une preuve de causalité.

# Partie 3 : La régression polynomiale

## À quoi ça sert ?

Certaines relations ne sont **pas des droites** : elles montent puis redescendent, ou s'accélèrent. La régression polynomiale **autorise une courbe**. Exemples en gestion d'actifs : l'effet de la **taille d'un fonds** sur sa performance (trop petit, il manque de moyens ; trop gros, il perd en agilité), ou la relation entre la volatilité et le rendement.

## Comment ça marche ?

On reste dans le même esprit que la régression linéaire, mais on laisse le modèle **plier sa ligne**. Le réglage clé est le **degré** : c'est la **souplesse** de la courbe.

| Degré | Forme de la courbe | Risque |
|---|---|---|
| 1 | une droite | trop rigide : **sous-apprentissage** |
| 2 | une courbe avec un seul virage (cloche ou cuvette) | souvent suffisant |
| 3 à 4 | deux ou trois virages | utile si la relation est complexe |
| 10 et plus | une courbe très ondulante | trop souple : **surapprentissage** |

## Notre cas

La performance nette de 80 fonds selon leur **encours** (en milliards d'euros) forme une cloche : une droite ne peut pas la représenter.

```python
# 80 fonds : encours de 0,5 à 15 Md EUR, performance nette en forme de cloche
encours = rng.uniform(0.5, 15, 80)
perf_nette = 2 + 1.6 * encours - 0.1 * encours ** 2 + rng.normal(0, 0.8, 80)

plt.scatter(encours, perf_nette)
plt.xlabel("Encours (Md EUR)")
plt.ylabel("Performance nette (%)")
plt.title("Performance selon la taille du fonds")
plt.show()
```

### Exercice 3.1 : essayer d'abord une droite

1. Entraînez une régression linéaire simple de `perf_nette` sur `encours`.
2. Tracez la droite et calculez le R².
3. Que constatez-vous ? Comment appelle-t-on ce phénomène ?

<details><summary>Correction</summary>

```python
X = encours.reshape(-1, 1)
y = perf_nette

droite = LinearRegression().fit(X, y)
x_grille = np.linspace(0.5, 15, 200).reshape(-1, 1)           # points réguliers pour tracer une ligne lisse

plt.scatter(encours, perf_nette, label="Données")
plt.plot(x_grille, droite.predict(x_grille), color="red", label="Droite")
plt.xlabel("Encours (Md EUR)")
plt.ylabel("Performance nette (%)")
plt.legend()
plt.show()
print("R² de la droite :", round(r2_score(y, droite.predict(X)), 2))
# La droite passe « à côté » de la cloche : R² proche de 0. C'est du SOUS-APPRENTISSAGE :
# le modèle est trop simple pour la structure des données.
```

</details>

### Exercice 3.2 : autoriser une courbe (degré 2)

1. Construisez `make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())` et entraînez-le.
2. Tracez la courbe obtenue et calculez le R².
3. Retrouvez la **taille de fonds idéale** : sur la grille `x_grille`, quel encours donne la performance prédite la plus élevée ?

<details><summary>Correction</summary>

```python
courbe = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
courbe.fit(X, y)

pred_grille = courbe.predict(x_grille)
plt.scatter(encours, perf_nette, label="Données")
plt.plot(x_grille, pred_grille, color="red", label="Courbe de degré 2")
plt.xlabel("Encours (Md EUR)")
plt.ylabel("Performance nette (%)")
plt.legend()
plt.show()
print("R² du degré 2 :", round(r2_score(y, courbe.predict(X)), 2))

meilleur_encours = x_grille[pred_grille.argmax(), 0]           # l'encours où la courbe est la plus haute
print(f"Encours idéal : environ {meilleur_encours:.1f} Md EUR")
# La courbe épouse la cloche (R² élevé) et situe l'optimum vers 8 Md EUR.
```

</details>

## Trop de souplesse : le surapprentissage

Avec un degré très élevé, la courbe finit par **passer exactement par chaque point d'entraînement**, hasard compris. Elle « récite » le passé au lieu de comprendre la relation, et se trompe sur de nouveaux fonds. C'est le **surapprentissage**.

| Situation | Sur les données d'entraînement | Sur les données de test | Diagnostic |
|---|---|---|---|
| Modèle trop simple | mauvais | mauvais | sous-apprentissage |
| Bon équilibre | bon | bon et proche | modèle fiable |
| Modèle trop souple | excellent | nettement moins bon | surapprentissage |

### Exercice 3.3 : comparer plusieurs degrés

1. Séparez les données en entraînement (70 %) et test (30 %).
2. Pour les degrés 1, 2, 3 et 10, entraînez un modèle polynomial (avec `StandardScaler`, qui évite les problèmes de calcul pour les degrés élevés).
3. Construisez un tableau d'erreur moyenne en entraînement et en test. Tracez les 4 courbes. Quel degré sous-apprend ? Lequel surapprend ?

<details><summary>Correction</summary>

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

def modele_poly(degre):
    return make_pipeline(PolynomialFeatures(degre, include_bias=False), StandardScaler(), LinearRegression())

lignes = []
plt.scatter(X_train, y_train, label="Entraînement", alpha=0.6)
plt.scatter(X_test, y_test, label="Test", alpha=0.6, marker="x")
for degre in [1, 2, 3, 10]:
    m = modele_poly(degre).fit(X_train, y_train)
    lignes.append({"degre": degre,
                   "erreur_entrainement": mean_absolute_error(y_train, m.predict(X_train)),
                   "erreur_test": mean_absolute_error(y_test, m.predict(X_test))})
    plt.plot(x_grille, m.predict(x_grille), label=f"degré {degre}")
plt.ylim(-5, 12)
plt.xlabel("Encours (Md EUR)")
plt.ylabel("Performance nette (%)")
plt.legend()
plt.show()
print(pd.DataFrame(lignes).set_index("degre").round(2))
# Degré 1 : erreurs élevées partout (sous-apprentissage).
# Degrés 2 et 3 : erreurs faibles et proches entre entraînement et test (bon équilibre).
# Degré 10 : l'erreur d'entraînement est la plus basse, mais l'erreur de test remonte (surapprentissage).
```

</details>

### Exercice 3.4 : choisir le degré avec la validation croisée

Pour les degrés de 1 à 10, calculez l'erreur moyenne en validation croisée (5 essais, `scoring="neg_mean_absolute_error"`, résultat à multiplier par -1). Tracez-la selon le degré et choisissez le degré à retenir.

<details><summary>Correction</summary>

```python
erreurs = []
for degre in range(1, 11):
    scores = cross_val_score(modele_poly(degre), X, y, cv=5, scoring="neg_mean_absolute_error")
    erreurs.append(-scores.mean())                         # scikit-learn renvoie l'erreur avec un signe négatif

plt.plot(range(1, 11), erreurs, marker="o")
plt.xlabel("Degré (souplesse de la courbe)")
plt.ylabel("Erreur moyenne (validation croisée)")
plt.title("Choix du degré")
plt.show()
print("Degré avec la plus petite erreur :", int(np.argmin(erreurs)) + 1)
# L'erreur chute jusqu'au degré 2, puis ne s'améliore plus. On retient le degré le plus simple dont l'erreur
# est proche du minimum : ici le degré 2.
```

</details>

### Exercice 3.5 : la précaution de l'extrapolation

Prédisez la performance d'un fonds de **25 Md EUR** (alors que les fonds observés vont de 0,5 à 15 Md EUR) avec les degrés 2 et 10. Les résultats sont-ils crédibles ?

<details><summary>Correction</summary>

```python
for degre in [2, 10]:
    m = modele_poly(degre).fit(X, y)
    print(f"degré {degre:2d} : performance prédite pour 25 Md EUR = {m.predict([[25.0]])[0]:.1f} %")
# Hors de la zone observée, même la courbe de degré 2 donne une valeur très négative, et le degré 10 une valeur absurde.
# Règle : ne jamais utiliser un modèle loin des données sur lesquelles il a appris.
```

</details>

## À retenir (partie 3)

- **Utilité** : modéliser des relations qui ne sont pas des droites (effet de taille, rendements non proportionnels).
- **Fonctionnement** : on autorise une courbe ; le **degré** règle sa souplesse.
- **Fiabilité** : comparer les erreurs **entraînement et test** et choisir le degré par **validation croisée**, en privilégiant le modèle le plus simple.
- **Précaution** : ne jamais prédire **en dehors de la plage observée** ; un modèle trop souple récite le passé.

# Partie 4 : L'arbre de décision

## À quoi ça sert ?

Jusqu'ici, nous prédisions un nombre. Ici, nous prédisons une **catégorie**, ici : « ce fonds va-t-il avoir une collecte positive, oui ou non ? ». Autres usages en gestion d'actifs : anticiper un risque de décollecte, classer des dossiers (conforme / à vérifier), repérer des fonds susceptibles de passer en surveillance.

L'arbre de décision a un atout majeur pour un gérant : il est **explicable**. Il produit des **règles lisibles** (« si la performance dépasse 7 % et la note ESG dépasse 4, alors collecte positive »), qu'on peut présenter à un comité.

## Comment ça marche ?

L'arbre fonctionne comme un **jeu de questions successives**, par exemple les « 20 questions ». À chaque étape, il choisit **la question la plus utile pour séparer** les fonds qui collectent de ceux qui ne collectent pas (« la performance dépasse-t-elle 7 % ? »). Il pose ensuite une deuxième question dans chaque branche, et ainsi de suite. À la fin du chemin, on arrive à une **feuille** qui donne la réponse, avec la proportion de fonds de cette feuille qui ont collecté.

Le réglage clé est la **profondeur** : le nombre maximal de questions successives.

## Notre cas

400 fonds, avec leur performance, leurs frais, leur note ESG et l'information « collecte positive ou non » (1 ou 0).

```python
n = 400
fonds_c = pd.DataFrame({
    "perf_1a_pct": rng.normal(5, 4, n),
    "frais_pct": np.clip(rng.normal(1.0, 0.3, n), 0.1, None),
    "esg_score": np.clip(rng.normal(4, 1.5, n), 1, 7),
})
# La probabilité de collecter augmente avec la performance et l'ESG, et diminue avec les frais
score = (0.30 * (fonds_c["perf_1a_pct"] - 5) - 2.5 * (fonds_c["frais_pct"] - 1)
         + 0.70 * (fonds_c["esg_score"] - 4))
fonds_c["collecte_positive"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

print(fonds_c["collecte_positive"].value_counts(normalize=True).round(2))
fonds_c.head()
```

### Exercice 4.1 : entraîner un petit arbre et le lire

1. Séparez variables explicatives et cible, puis découpez en entraînement (75 %) et test (25 %) avec `stratify=y` (pour conserver la même proportion de oui/non).
2. Entraînez `DecisionTreeClassifier(max_depth=2, random_state=42)` : 2 questions successives au maximum.
3. Affichez l'arbre (`plot_tree`, avec `impurity=False` pour un affichage simple) puis ses règles (`export_text`).
4. Lisez à voix haute les règles : lesquelles sont intuitives ?

<details><summary>Correction</summary>

```python
variables = ["perf_1a_pct", "frais_pct", "esg_score"]
X = fonds_c[variables]
y = fonds_c["collecte_positive"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

arbre = DecisionTreeClassifier(max_depth=2, random_state=42)    # 2 questions successives au maximum
arbre.fit(X_train, y_train)

plt.figure(figsize=(11, 5))
plot_tree(arbre, feature_names=variables, class_names=["non", "oui"], filled=True, rounded=True, impurity=False)
plt.show()
print(export_text(arbre, feature_names=variables))
# Chaque case indique la question posée, le nombre de fonds concernés (samples), la répartition [non, oui] (value)
# et la réponse majoritaire (class). Les règles sont intuitives : performance élevée et bonne note ESG vont vers « oui ».
```

</details>

### Exercice 4.2 : prédire sur de nouveaux fonds

1. Prédisez la classe d'un fonds à 8 % de performance, 0,5 % de frais et note ESG de 5.
2. Affichez aussi la probabilité (`predict_proba`) : comment la comprendre ?
3. Faites de même pour un fonds à 2 % de performance, 1,4 % de frais et note ESG de 3.

<details><summary>Correction</summary>

```python
nouveaux = pd.DataFrame({"perf_1a_pct": [8.0, 2.0], "frais_pct": [0.5, 1.4], "esg_score": [5.0, 3.0]})
print("Réponses (1 = collecte positive) :", arbre.predict(nouveaux))
print("Probabilités [non, oui] :\n", arbre.predict_proba(nouveaux).round(2))
# La probabilité correspond à la proportion de fonds d'entraînement de la même feuille qui ont collecté :
# ce n'est pas une certitude, mais un niveau de confiance à relier au risque pris.
```

</details>

## Comment juger si l'arbre est fiable ?

Pour une catégorie, on compte les **bonnes et mauvaises réponses** dans une **matrice de confusion** :

| | Le modèle dit « non » | Le modèle dit « oui » |
|---|---|---|
| **En réalité : non** | bonne réponse (VN) | **fausse alerte** (FP) : on annonçait une collecte, elle n'a pas eu lieu |
| **En réalité : oui** | **opportunité manquée** (FN) : le fonds a collecté sans qu'on l'ait vu venir | bonne réponse (VP) |

Quatre indicateurs en découlent, à lire en langage simple :

| Indicateur | La question à se poser |
|---|---|
| **Accuracy** | quelle part de toutes les réponses est correcte ? |
| **Précision** | quand le modèle dit « oui », a-t-il raison ? (importante si une fausse alerte coûte cher) |
| **Rappel** | parmi les vrais « oui », combien le modèle en a-t-il repéré ? (important si rater une opportunité ou un risque coûte cher) |
| **F1** | un compromis entre précision et rappel, en un seul chiffre |

**Attention à l'accuracy seule** : si 95 % des fonds sont « non », un modèle qui répond toujours « non » a 95 % de bonnes réponses sans rien apprendre. D'où la **référence naïve** (toujours répondre la catégorie majoritaire) et la matrice de confusion.

**Le bon indicateur dépend du métier** : pour détecter un risque de décollecte, on veut un rappel élevé (ne rien rater). Pour cibler une campagne commerciale coûteuse, on veut une précision élevée.

### Exercice 4.3 : lire la matrice de confusion

1. Calculez les prédictions sur le test, puis la matrice de confusion (`confusion_matrix`) et affichez-la avec `ConfusionMatrixDisplay.from_predictions`.
2. Affichez accuracy, précision, rappel et F1 avec les fonctions de scikit-learn.
3. Comparez l'accuracy à celle de la référence naïve. Le modèle apporte-t-il quelque chose ?
4. Pour votre métier, de quelle erreur auriez-vous le plus peur : la fausse alerte ou l'opportunité manquée ?

<details><summary>Correction</summary>

```python
y_pred = arbre.predict(X_test)

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["non", "oui"], cmap="Blues")
plt.title("Matrice de confusion (test)")
plt.show()

print(f"Accuracy  : {accuracy_score(y_test, y_pred):.2f}")
print(f"Précision : {precision_score(y_test, y_pred):.2f}")
print(f"Rappel    : {recall_score(y_test, y_pred):.2f}")
print(f"F1        : {f1_score(y_test, y_pred):.2f}")

reference = max(y_test.mean(), 1 - y_test.mean())          # toujours répondre la catégorie la plus fréquente
print("Accuracy de la référence naïve :", round(reference, 2))
# Le modèle bat la référence naïve, mais avec un arbre de seulement 2 questions il se trompe encore souvent.
# Le choix entre précision et rappel est une décision métier, pas statistique.
```

</details>

## Combien de questions poser ? Profondeur et surapprentissage

Un arbre **très profond** pose tant de questions qu'il finit par isoler chaque fonds de l'historique : il **récite le passé**. Comme pour la courbe trop souple de la partie 3, il est brillant sur les données connues et décevant sur de nouveaux fonds.

### Exercice 4.4 : profondeur et surapprentissage

Pour une profondeur de 1 à 12, entraînez un arbre et mesurez l'accuracy sur l'entraînement et sur le test. Tracez les deux courbes. Que se passe-t-il quand la profondeur augmente ?

<details><summary>Correction</summary>

```python
profondeurs = range(1, 13)
acc_train, acc_test = [], []
for d in profondeurs:
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    acc_train.append(accuracy_score(y_train, m.predict(X_train)))
    acc_test.append(accuracy_score(y_test, m.predict(X_test)))

plt.plot(profondeurs, acc_train, marker="o", label="entraînement (données connues)")
plt.plot(profondeurs, acc_test, marker="o", label="test (nouveaux fonds)")
plt.xlabel("Nombre maximal de questions successives")
plt.ylabel("Part de bonnes réponses")
plt.legend()
plt.title("Surapprentissage d'un arbre")
plt.show()
# Sur les données connues, l'arbre tend vers 100 % de bonnes réponses (il récite).
# Sur de nouveaux fonds, le score plafonne puis stagne : l'écart qui se creuse est le signe du surapprentissage.
```

</details>

### Exercice 4.5 : choisir la profondeur et voir quelles variables comptent

1. Pour une profondeur de 1 à 10, calculez la part de bonnes réponses en validation croisée (5 essais) sur l'entraînement, et retenez la meilleure profondeur.
2. Entraînez l'arbre final avec cette profondeur et `min_samples_leaf=10` (chaque feuille doit contenir au moins 10 fonds : cela évite les règles trop spécifiques). Évaluez-le **une seule fois** sur le test.
3. Affichez l'importance de chaque variable (`feature_importances_`). Que vous apprend-elle sur ce qui fait collecter un fonds ?

<details><summary>Correction</summary>

```python
moyennes = []
for d in range(1, 11):
    m = DecisionTreeClassifier(max_depth=d, random_state=42)
    moyennes.append(cross_val_score(m, X_train, y_train, cv=5, scoring="accuracy").mean())

meilleure_prof = int(np.argmax(moyennes)) + 1
print("Profondeur retenue :", meilleure_prof)

arbre_final = DecisionTreeClassifier(max_depth=meilleure_prof, min_samples_leaf=10, random_state=42)
arbre_final.fit(X_train, y_train)
y_pred = arbre_final.predict(X_test)
print(f"Test : accuracy {accuracy_score(y_test, y_pred):.2f} | précision {precision_score(y_test, y_pred):.2f} | "
      f"rappel {recall_score(y_test, y_pred):.2f} | F1 {f1_score(y_test, y_pred):.2f}")

print(pd.Series(arbre_final.feature_importances_, index=variables).sort_values(ascending=False).round(2))
# L'importance indique quelles variables ont le plus servi à séparer les fonds qui collectent des autres :
# ici la performance arrive en tête, suivie de l'ESG puis des frais.
```

</details>

## À retenir (partie 4)

- **Utilité** : répondre par une catégorie (collecte positive ou non, risque ou non) avec des **règles lisibles et présentables**.
- **Fonctionnement** : une suite de questions successives, chacune choisie pour mieux séparer les cas.
- **Fiabilité** : **matrice de confusion**, précision, rappel, F1, toujours comparés à une **référence naïve** ; le choix de l'indicateur dépend du coût de chaque erreur.
- **Précaution** : un arbre trop profond récite le passé. On règle la profondeur par **validation croisée** et on garde le **test** pour le jugement final.

# Partie 5 : K-Means, trouver des familles de fonds

## À quoi ça sert ?

Ici, **personne n'a défini les groupes à l'avance**. On demande au modèle de **découvrir des familles** d'éléments qui se ressemblent. Usages en gestion d'actifs :

- **segmenter un univers de fonds** (prudents, équilibrés, dynamiques) à partir de leurs caractéristiques réelles plutôt que de leur étiquette commerciale ;
- repérer des **fonds atypiques** qui ne ressemblent à aucune famille ;
- segmenter une **clientèle** pour adapter une offre.

## Comment ça marche ?

On choisit le **nombre de familles** (K). Le modèle procède ensuite comme un animateur qui forme des équipes :

1. il place K « **centres** » au hasard ;
2. chaque fonds **rejoint le centre le plus proche** ;
3. chaque centre **se déplace au milieu de son groupe** ;
4. on recommence 2 et 3 jusqu'à ce que plus personne ne change de groupe.

## Notre cas

210 fonds décrits par leur **volatilité** et leur **performance sur un an**. On soupçonne trois familles, mais on ne les connaît pas.

```python
# 3 profils cachés de 70 fonds chacun (on les "oublie" ensuite : le modèle ne les connaît pas)
profils = {
    "Prudent":   (1.5, 0.7, 2.5, 0.5),     # (volatilité moyenne, dispersion, performance moyenne, dispersion)
    "Équilibré": (8.0, 2.0, 5.0, 1.0),
    "Dynamique": (17.0, 3.0, 9.0, 1.5),
}
lignes, vrai_profil = [], []
for nom, (vm, vs, pm, ps) in profils.items():
    for _ in range(70):
        lignes.append([rng.normal(vm, vs), rng.normal(pm, ps)])
        vrai_profil.append(nom)

fonds_k = pd.DataFrame(lignes, columns=["volatilite_pct", "perf_1a_pct"])
fonds_k["encours_meur"] = rng.lognormal(6.3, 0.9, len(fonds_k))     # utilisé pour une démonstration plus loin
vrai_profil = np.array(vrai_profil)

plt.scatter(fonds_k["volatilite_pct"], fonds_k["perf_1a_pct"])
plt.xlabel("Volatilité (%)")
plt.ylabel("Performance 1 an (%)")
plt.title("Les fonds : combien de familles voyez-vous ?")
plt.show()
```

## Première précaution : mettre les variables à la même échelle

K-Means décide qu'un fonds est « proche » d'un autre en comparant leurs caractéristiques. Si une variable a des valeurs très grandes (l'encours, en millions d'euros) et une autre des valeurs petites (une volatilité en %), **la première écrase la seconde**. On **met donc toujours les variables à la même échelle** avec `StandardScaler` avant de lancer K-Means.

### Exercice 5.1 : lancer K-Means

1. Mettez `volatilite_pct` et `perf_1a_pct` à la même échelle avec `StandardScaler`.
2. Entraînez `KMeans(n_clusters=3, n_init=10, random_state=42)` (`n_init=10` : 10 essais de départ, on garde le meilleur).
3. Tracez les fonds colorés par famille, avec les centres (marque `X`).
4. Affichez les centres dans les unités d'origine (`scaler.inverse_transform`) : que représente chaque centre ?

<details><summary>Correction</summary>

```python
scaler = StandardScaler().fit(fonds_k[["volatilite_pct", "perf_1a_pct"]])
Z = scaler.transform(fonds_k[["volatilite_pct", "perf_1a_pct"]])      # variables mises à la même échelle

km = KMeans(n_clusters=3, n_init=10, random_state=42)
km.fit(Z)
fonds_k["groupe"] = km.labels_                                          # famille attribuée à chaque fonds

centres = scaler.inverse_transform(km.cluster_centers_)                 # retour à la volatilité et à la performance réelles
plt.scatter(fonds_k["volatilite_pct"], fonds_k["perf_1a_pct"], c=fonds_k["groupe"], cmap="viridis", alpha=0.7)
plt.scatter(centres[:, 0], centres[:, 1], c="red", marker="X", s=200, label="Centres")
plt.xlabel("Volatilité (%)")
plt.ylabel("Performance 1 an (%)")
plt.legend()
plt.title("Trois familles de fonds trouvées par K-Means")
plt.show()
print(pd.DataFrame(centres, columns=["volatilite_pct", "perf_1a_pct"]).round(1))
# Chaque centre représente le « fonds type » de sa famille : volatilité et performance moyennes du groupe.
```

</details>

### Exercice 5.2 : voir le modèle « chercher » ses groupes

On limite le nombre d'étapes de l'algorithme (`max_iter`) pour voir les centres se déplacer. Affichez 4 graphiques : après 1, 2, 3 puis 10 étapes (`KMeans(n_clusters=3, init="random", n_init=1, max_iter=..., random_state=3)`).

<details><summary>Correction</summary>

```python
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True, sharey=True)
for ax, etapes in zip(axes, [1, 2, 3, 10]):
    km_etape = KMeans(n_clusters=3, init="random", n_init=1, max_iter=etapes, random_state=3).fit(Z)
    ax.scatter(Z[:, 0], Z[:, 1], c=km_etape.labels_, s=10, alpha=0.6)
    ax.scatter(km_etape.cluster_centers_[:, 0], km_etape.cluster_centers_[:, 1], c="red", marker="X", s=150)
    ax.set_title(f"Après {etapes} étape(s)")
plt.tight_layout()
plt.show()
# Les centres (X rouges) partent d'une position quelconque, puis se déplacent vers le milieu de leur groupe
# jusqu'à se stabiliser : c'est tout le principe de K-Means.
```

</details>

### Exercice 5.3 : l'effet de l'échelle

Comparez trois essais avec trois familles, en mesurant à quel point les familles trouvées ressemblent aux vrais profils cachés (`adjusted_rand_score`, de 0 = hasard à 1 = identique ; cette vérité n'existe que dans cet exemple) :

1. volatilité, performance **et encours, sans mise à l'échelle** ;
2. les mêmes trois variables **mises à l'échelle** ;
3. volatilité et performance seulement, mises à l'échelle.

<details><summary>Correction</summary>

```python
cols3 = ["volatilite_pct", "perf_1a_pct", "encours_meur"]

essai1 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(fonds_k[cols3])
essai2 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(fonds_k[cols3]))
essai3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Z)

print("1) avec encours, sans mise à l'échelle :", round(adjusted_rand_score(vrai_profil, essai1), 2))
print("2) avec encours, mis à l'échelle        :", round(adjusted_rand_score(vrai_profil, essai2), 2))
print("3) volatilité + performance seulement   :", round(adjusted_rand_score(vrai_profil, essai3), 2))
# 1) L'encours (de l'ordre de plusieurs centaines de M EUR) écrase les autres variables : les familles n'ont plus de sens.
# 2) La mise à l'échelle aide, mais l'encours n'a rien à voir avec le profil de risque et brouille encore le résultat.
# 3) Avec les seules variables pertinentes, les familles retrouvées sont presque identiques aux vrais profils.
# Leçon : mettre à l'échelle ne dispense pas de choisir des variables pertinentes.
```

</details>

## Comment juger un résultat de clustering ?

Il n'y a pas de « bonne réponse » connue. On juge donc différemment :

| Critère | Ce qu'il dit | Comment le lire |
|---|---|---|
| **Compacité** (« inertie ») | à quel point les fonds sont proches du centre de leur famille | diminue toujours quand on ajoute des familles ; on cherche le **coude** : le point où ajouter une famille n'apporte presque plus rien |
| **Silhouette** | les familles sont-elles bien séparées les unes des autres ? | entre -1 et 1 ; proche de 1 : familles bien distinctes ; proche de 0 : familles qui se chevauchent |
| **Sens métier** | peut-on décrire chaque famille en une phrase ? | un segment doit être compréhensible et utile à un gérant |
| **Stabilité** | retrouve-t-on les mêmes familles si on relance avec un autre point de départ ? | des familles stables sont plus fiables |

### Exercice 5.4 : choisir le nombre de familles

Pour K de 2 à 7, calculez la compacité (`inertia_`) et la silhouette (`silhouette_score`). Tracez les deux courbes. Quel nombre de familles retenez-vous ?

<details><summary>Correction</summary>

```python
resultats = []
for k in range(2, 8):
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    resultats.append({"K": k, "compacite": m.inertia_, "silhouette": silhouette_score(Z, m.labels_)})
res = pd.DataFrame(resultats).set_index("K")
print(res.round(2))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
res["compacite"].plot(marker="o", ax=axes[0], title="Compacité : chercher le coude")
res["silhouette"].plot(marker="o", ax=axes[1], title="Silhouette : chercher le maximum")
plt.tight_layout()
plt.show()
# La compacité s'améliore toujours, mais le coude apparaît à K = 3. La silhouette est quasi identique pour K = 2 et K = 3 :
# le coude et le sens métier (prudent, équilibré, dynamique) départagent en faveur de 3 familles.
```

</details>

### Exercice 5.5 : décrire les familles et tester leur stabilité

1. Avec K = 3, calculez le nombre de fonds, la volatilité moyenne et la performance moyenne de chaque famille. Donnez un nom métier à chacune.
2. Relancez K-Means avec 5 points de départ différents (`n_init=1`, `random_state` de 1 à 5) et mesurez à chaque fois la ressemblance avec le premier résultat (`adjusted_rand_score`). Les familles sont-elles stables ?

<details><summary>Correction</summary>

```python
fonds_k["groupe"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Z)

profil = fonds_k.groupby("groupe").agg(nb_fonds=("groupe", "size"),
                                       volatilite=("volatilite_pct", "mean"),
                                       performance=("perf_1a_pct", "mean")).round(1)
print(profil)
# Noms possibles : volatilité d'environ 1,6 % et performance d'environ 2,6 % = « Prudent » ;
# environ 8 % et 5,1 % = « Équilibré » ; environ 16 % et 8,9 % = « Dynamique ».

reference = fonds_k["groupe"].to_numpy()
for graine in [1, 2, 3, 4, 5]:
    autre = KMeans(n_clusters=3, n_init=1, random_state=graine).fit_predict(Z)
    print(f"point de départ {graine} : ressemblance avec le premier résultat = {adjusted_rand_score(reference, autre):.2f}")
# Des valeurs proches de 1 : les mêmes familles réapparaissent à chaque fois, elles sont stables.
```

</details>

## Limites et précautions

- Il faut **choisir le nombre de familles** à l'avance (d'où le coude et la silhouette).
- K-Means forme des groupes plutôt **ronds et de tailles comparables** : il rate les familles de forme étrange.
- Il est sensible aux **valeurs extrêmes** (un fonds très atypique peut déformer une famille).
- Le résultat dépend des **variables choisies** : changez-les, vous obtenez d'autres familles.
- Un groupe n'est **utile que s'il a un sens métier** et conduit à une action.

## À retenir (partie 5)

- **Utilité** : découvrir des familles de fonds sans étiquette préétablie, segmenter, repérer des atypiques.
- **Fonctionnement** : des centres se déplacent jusqu'à représenter au mieux leurs groupes.
- **Fiabilité** : variables **à la même échelle**, nombre de familles choisi par le **coude** et la **silhouette**, groupes **décrits et stables**.
- **Précaution** : le choix des variables compte plus que l'algorithme.

# Partie 6 : Mise en pratique

## Quel modèle pour quelle question ?

| Votre question | Famille | Modèle | Comment juger | Précaution principale |
|---|---|---|---|---|
| Combien va valoir ceci à partir de cela ? | Prédire un nombre | Régression linéaire | R², erreur moyenne, résidus, test | relation passée ≠ garantie future |
| Plusieurs facteurs jouent-ils ? Lesquels pèsent ? | Prédire un nombre | Régression multiple | R², comparaison à la référence naïve, validation croisée | corrélation ≠ causalité |
| La relation est-elle courbe ? | Prédire un nombre | Régression polynomiale | erreurs entraînement vs test | pas d'extrapolation, pas de degré excessif |
| Oui ou non ? Quelle catégorie ? | Prédire une catégorie | Arbre de décision | matrice de confusion, précision, rappel, F1 | arbre trop profond = surapprentissage |
| Quelles familles dans mes fonds ? | Trouver des groupes | K-Means | coude, silhouette, sens métier, stabilité | choix des variables et mise à l'échelle |

## Réutiliser un modèle

Un modèle entraîné peut être **sauvegardé** et réutilisé plus tard, par vous ou par un collègue, sans repartir de zéro. On sauvegarde un **pipeline** : un objet qui contient à la fois la mise à l'échelle et le modèle, de sorte qu'aucune étape ne soit oubliée.

### Exercice 6.1 : sauvegarder et réutiliser un modèle

1. Construisez un `Pipeline` (mise à l'échelle + régression linéaire) entraîné sur le tableau `fonds` de la partie 2, pour prédire `flux_net_meur` à partir de `perf_1a_pct`, `frais_pct` et `esg_score`.
2. Sauvegardez-le avec `joblib.dump` dans `modele_collecte.joblib`.
3. Rechargez-le (`joblib.load`) et estimez la collecte d'un nouveau fonds (6 % de performance, 0,6 % de frais, note ESG de 5).
4. Vérifiez que le modèle rechargé donne les mêmes réponses que l'original.

<details><summary>Correction</summary>

```python
variables_reg = ["perf_1a_pct", "frais_pct", "esg_score"]
pipeline = Pipeline([("echelle", StandardScaler()), ("reg", LinearRegression())])
pipeline.fit(fonds[variables_reg], fonds["flux_net_meur"])

joblib.dump(pipeline, "modele_collecte.joblib")            # la mise à l'échelle ET le modèle sont sauvegardés
recharge = joblib.load("modele_collecte.joblib")

nouveau = pd.DataFrame({"perf_1a_pct": [6.0], "frais_pct": [0.6], "esg_score": [5.0]})
print("Collecte estimée :", round(recharge.predict(nouveau)[0], 1), "M EUR")
print("Mêmes réponses que l'original :", np.allclose(pipeline.predict(fonds[variables_reg]), recharge.predict(fonds[variables_reg])))
# Noter avec le fichier les versions de Python et de scikit-learn utilisées : un modèle rechargé avec une autre version
# peut se comporter différemment.
```

</details>

## Mini-projet : trois modèles sur un même univers de fonds

**Contexte** : votre responsable souhaite un premier regard « data science » sur l'univers de 300 fonds de la partie 2.

**À réaliser** :

1. **Prédire un nombre** : estimer `flux_net_meur` avec une régression multiple (test à 25 %). Donner R² et erreur moyenne, et les comparer à la référence naïve.
2. **Prédire une catégorie** : créer `collecte_positive` (flux strictement positif) et entraîner un arbre de décision (profondeur choisie par validation croisée). Donner matrice de confusion, précision, rappel et F1 sur le test.
3. **Trouver des familles** : segmenter les fonds avec K-Means sur `perf_1a_pct`, `frais_pct`, `esg_score` et `volatilite_pct` (mises à l'échelle). Choisir le nombre de familles avec la silhouette et décrire chaque famille.
4. Présenter les résultats dans un **tableau récapitulatif** exporté en CSV.
5. Rédiger **3 lignes** pour un comité d'investissement : ce que l'on peut dire, ce qu'il faut vérifier, les limites.

**Grille d'évaluation** : démarche entraînement/test correcte /5, indicateurs bien choisis et bien lus /5, choix du nombre de familles justifié /3, tableau et export /3, commentaire pour le comité /4.

### Mini-projet

Réalisez les cinq points du mini-projet.

<details><summary>Correction</summary>

```python
# ---------- 1) Prédire un nombre ----------
variables = ["perf_1a_pct", "frais_pct", "esg_score"]
X = fonds[variables]
y_reg = fonds["flux_net_meur"]
Xtr, Xte, ytr, yte = train_test_split(X, y_reg, test_size=0.25, random_state=42)

reg = Pipeline([("echelle", StandardScaler()), ("reg", LinearRegression())]).fit(Xtr, ytr)
p = reg.predict(Xte)
r2_reg, mae_reg = r2_score(yte, p), mean_absolute_error(yte, p)
mae_naif = mean_absolute_error(yte, np.full(len(yte), ytr.mean()))
print(f"Régression : R² = {r2_reg:.2f} | erreur moyenne = {mae_reg:.1f} M EUR | référence naïve = {mae_naif:.1f} M EUR")

# ---------- 2) Prédire une catégorie ----------
y_clf = (fonds["flux_net_meur"] > 0).astype(int)
Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y_clf, test_size=0.25, random_state=42, stratify=y_clf)

scores_prof = [cross_val_score(DecisionTreeClassifier(max_depth=d, min_samples_leaf=10, random_state=42),
                               Xtr2, ytr2, cv=5).mean() for d in range(1, 9)]
prof = int(np.argmax(scores_prof)) + 1
arbre = DecisionTreeClassifier(max_depth=prof, min_samples_leaf=10, random_state=42).fit(Xtr2, ytr2)
pc = arbre.predict(Xte2)
print("Profondeur retenue :", prof)
print(confusion_matrix(yte2, pc))
print(f"Arbre : précision {precision_score(yte2, pc):.2f} | rappel {recall_score(yte2, pc):.2f} | F1 {f1_score(yte2, pc):.2f}")

# ---------- 3) Trouver des familles ----------
cols_km = ["perf_1a_pct", "frais_pct", "esg_score", "volatilite_pct"]
Zk = StandardScaler().fit_transform(fonds[cols_km])
sil = {k: silhouette_score(Zk, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Zk)) for k in range(2, 7)}
k_opt = max(sil, key=sil.get)
fonds["famille"] = KMeans(n_clusters=k_opt, n_init=10, random_state=42).fit_predict(Zk)
print("Silhouette par nombre de familles :", {k: round(v, 2) for k, v in sil.items()}, "| retenu :", k_opt)
print(fonds.groupby("famille")[cols_km + ["flux_net_meur"]].mean().round(1).assign(nb=fonds.groupby("famille").size()))

# ---------- 4) Tableau récapitulatif ----------
recap = pd.DataFrame([
    ["Régression multiple", "flux_net_meur", f"R² = {r2_reg:.2f} ; erreur moyenne = {mae_reg:.1f} M EUR", f"référence naïve : {mae_naif:.1f} M EUR"],
    ["Arbre de décision", "collecte_positive", f"précision {precision_score(yte2, pc):.2f} ; rappel {recall_score(yte2, pc):.2f} ; F1 {f1_score(yte2, pc):.2f}", f"profondeur {prof}"],
    ["K-Means", "aucune (non supervisé)", f"silhouette = {sil[k_opt]:.2f}", f"{k_opt} familles"],
], columns=["modele", "cible", "evaluation", "remarque"])
print(recap)
recap.to_csv("recapitulatif_modeles.csv", index=False)
# ---------- 5) Commentaire pour le comité ----------
# La régression explique l'essentiel de la collecte et divise l'erreur par plus de deux par rapport à la référence naïve.
# L'arbre classe correctement la grande majorité des fonds ; à vérifier : le coût d'une fausse alerte face à celui d'une opportunité manquée.
# Les familles sont interprétables mais peu nettement séparées (silhouette modérée).
# Limites : données simulées, pas de dimension temporelle ; résultats à valider sur un historique réel avant toute décision.
```

</details>

# QCM de validation

1. Estimer la collecte nette d'un fonds en millions d'euros est une question de : a) classification b) prédiction d'un nombre (régression) c) regroupement d) archivage
2. Prédire « ce fonds va-t-il collecter : oui ou non » est une question de : a) prédiction d'un nombre b) classification c) regroupement d) extrapolation
3. Le bêta d'un fonds, c'est : a) son rendement quand l'indice est à zéro b) sa sensibilité aux mouvements de l'indice c) son niveau de frais d) sa note ESG
4. Un R² proche de 0 signifie que le modèle : a) est parfait b) n'explique pas mieux que de prédire toujours la moyenne c) n'a pas d'erreur d) a surappris
5. Pourquoi garder un jeu de test ? a) pour gagner du temps b) pour juger le modèle sur des cas qu'il n'a jamais vus c) pour augmenter le R² d) pour supprimer des fonds
6. Un modèle brillant sur le passé mais décevant sur de nouveaux fonds souffre de : a) sous-apprentissage b) surapprentissage c) manque de données d) trop de variables explicatives
7. Pour détecter un risque de décollecte sans rien rater, quel indicateur privilégier ? a) la précision b) le rappel c) l'accuracy seule d) le R²
8. Pourquoi comparer un modèle à une référence naïve ? a) c'est obligatoire b) pour vérifier qu'il apporte une vraie information par rapport à une réponse triviale c) pour accélérer le calcul d) pour choisir K
9. Que fait K-Means ? a) il prédit une collecte b) il regroupe des fonds qui se ressemblent, sans réponse préétablie c) il classe oui/non d) il trace une droite
10. Pourquoi mettre les variables à la même échelle avant K-Means ? a) pour supprimer des fonds b) pour qu'une variable à grandes valeurs ne domine pas les autres c) pour augmenter K d) pour obtenir des résultats aléatoires

**Corrigé** : 1-b, 2-b, 3-b, 4-b, 5-b, 6-b, 7-b, 8-b, 9-b, 10-b.

## Bonnes pratiques

- **Regarder les données** avant de modéliser.
- Se comparer à une **référence naïve**.
- **Garder un jeu de test** et ne le regarder qu'à la fin.
- Préférer le **modèle le plus simple** qui répond au besoin.
- Choisir les réglages (degré, profondeur, nombre de familles) par **validation croisée** ou par les critères adaptés.
- Mettre les variables **à la même échelle** pour K-Means ou pour comparer des coefficients.
- Vérifier que le résultat a un **sens métier** et que le **bon indicateur** a été choisi selon le coût des erreurs.
- Documenter le modèle (données, indicateurs, limites) et le **faire valider** avant tout usage en décision d'investissement.

## Pour aller plus loin

- Ensembles d'arbres (forêts aléatoires, gradient boosting) pour gagner en précision.
- Régression logistique pour estimer des probabilités.
- Validation temporelle (ne jamais entraîner sur le futur) pour les données financières datées.
- Explication des modèles complexes (importance des variables, SHAP).
