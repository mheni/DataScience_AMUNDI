# Atelier 2 : Probabilités et lois de probabilité appliquées à la gestion d'actifs (version commentée)

**Public** : participants gérants d'actifs, analystes, risk managers (niveau débutant à intermédiaire en Python)
**Durée** : 1 journée (environ 6 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : Atelier 1 (Python, pandas, matplotlib)

**Contexte fil rouge** : vous travaillez dans une équipe de gestion d'un gérant d'actifs européen. Vous devez (1) comprendre le comportement de souscription des investisseurs selon leur profil, (2) modéliser des rendements, des délais entre ordres et des volumes d'ordres avec des **lois de probabilité**, (3) estimer un **risque de liquidité** (rachats).

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les paramètres (probabilités, moyennes, seuils) sont pédagogiques et ne constituent pas une méthodologie de production.

## Comment lire cet atelier

Cette version est **entièrement commentée** :

- **avant chaque code**, un encadré « Avant de coder » explique l'idée avec des mots simples et un exemple de gestion d'actifs ;
- **dans chaque code**, chaque ligne importante est commentée (le texte après `#` explique ce que fait la ligne) ;
- **après chaque code**, une rubrique « Ce que vous devez constater » dit comment lire le résultat.

## Objectifs pédagogiques

1. Comprendre les notions de base : **moyenne, médiane, écart-type, quantile** et leur lien avec le risque (la volatilité est un écart-type).
2. Distinguer \(P(E)\), \(P(F)\), \(P(E|F)\) et \(P(E,F)\) sur des données simulées.
3. Vérifier l'indépendance de deux événements et la formule de Bayes en Python.
4. Générer des échantillons avec NumPy et tracer des densités théoriques avec `scipy.stats`.
5. Comparer histogramme observé et distribution théorique (uniforme, normale, exponentielle, binomiale, Poisson).
6. Relier chaque loi à un phénomène de gestion d'actifs (rendements, délais, nombre d'ordres, mois gagnants).
7. Estimer une probabilité de risque (VaR, rachats massifs) par formule et par simulation.

## Glossaire : les mots à connaître

| Mot | Signification simple | Exemple en gestion d'actifs |
|---|---|---|
| **Probabilité** | la chance qu'un événement se produise, entre 0 (impossible) et 1 (certain). En pratique : la **proportion** de cas où il se produit | 0,45 = 45 % des investisseurs souscrivent |
| **Événement** | une situation que l'on peut constater ou non | « l'investisseur souscrit », « le rendement est négatif » |
| **Population** | l'ensemble de ce que l'on étudie | 100 000 investisseurs |
| **Simulation** | fabriquer des données avec l'ordinateur en respectant des règles de probabilité | générer 100 000 investisseurs fictifs |
| **Moyenne** | la valeur « centrale » obtenue en additionnant et en divisant par le nombre de valeurs | rendement moyen d'un fonds : 5 % par an |
| **Médiane** | la valeur du milieu : la moitié des valeurs est en dessous, la moitié au-dessus | performance médiane des fonds d'une catégorie |
| **Écart-type** | la **dispersion** : de combien, en moyenne, les valeurs s'écartent de la moyenne | **la volatilité d'un fonds est l'écart-type de ses rendements** |
| **Quantile / percentile** | la valeur sous laquelle se trouve une proportion donnée des observations | le quantile à 5 % des rendements sert à calculer la VaR |
| **Loi de probabilité** | la « forme » que prennent les valeurs d'un phénomène : où elles sont fréquentes, où elles sont rares | les rendements suivent souvent une forme en cloche (loi normale) |
| **Graine aléatoire** | un nombre qui fige le hasard de l'ordinateur pour obtenir toujours les mêmes tirages | `seed = 42` |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et notions de base : moyenne, écart-type, quantile | 60 min |
| 1 | Probabilité conditionnelle : comportement de souscription | 100 min |
| 2 | Lois de probabilité et visualisation | 130 min |
| 3 | Mini-projet : risque de liquidité (rachats) | 50 min |
| 4 | QCM et bilan | 20 min |

# Module 0 : Mise en place et notions de base

## 0.1 Les outils de Python

Avant de coder, voici à quoi sert chaque bibliothèque utilisée dans l'atelier :

| Bibliothèque | Nom court | À quoi elle sert |
|---|---|---|
| **NumPy** | `np` | calculer sur des listes de nombres et **tirer des nombres au hasard** |
| **pandas** | `pd` | manipuler des tableaux de données (comme un Excel, avec des colonnes nommées) |
| **matplotlib** | `plt` | tracer des graphiques |
| **SciPy (stats)** | `stats` | fournir les **lois de probabilité** toutes prêtes (normale, exponentielle, binomiale, Poisson...) |

**La graine aléatoire.** Un ordinateur ne tire pas vraiment au hasard : il suit une formule qui *ressemble* au hasard. La **graine** (`seed`, ici 42) est le point de départ de cette formule. Avec la même graine, **tous les participants obtiennent exactement les mêmes nombres**, ce qui permet de comparer les résultats et de refaire un calcul à l'identique.

```python
import numpy as np                   # NumPy : calcul sur des tableaux de nombres et tirages aléatoires (abrégé np)
import pandas as pd                  # pandas : tableaux de données avec colonnes nommées (abrégé pd)
import matplotlib.pyplot as plt      # matplotlib : graphiques (abrégé plt)
from scipy import stats              # SciPy : lois de probabilité (norm, expon, binom, poisson...)

rng = np.random.default_rng(42)      # crée le générateur de hasard, démarré avec la graine 42 (résultats reproductibles)
```

## 0.2 Moyenne, écart-type, quantile : les notions de base

### La moyenne : le centre

La moyenne d'un fonds sur 5 ans, c'est la somme de ses rendements annuels divisée par 5. Elle dit **où se situe le centre**, mais ne dit rien de la **régularité**.

### L'écart-type : la dispersion (et donc le risque)

Deux fonds peuvent avoir **le même rendement moyen de 5 %** et pourtant être très différents : l'un fait 4 %, 6 %, 5 %, 7 %, 3 % (régulier), l'autre fait -5 %, 15 %, 0 %, 12 %, 3 % (très irrégulier). **L'écart-type mesure cette irrégularité** : c'est, en gros, *l'écart typique entre chaque valeur et la moyenne*, exprimé dans la même unité que les valeurs (ici des %).

- **Écart-type petit** : les valeurs restent proches de la moyenne, le fonds est **régulier**.
- **Écart-type grand** : les valeurs s'éloignent beaucoup de la moyenne, le fonds est **imprévisible**.

> **En finance, la volatilité d'un fonds est l'écart-type de ses rendements.** Quand on dit « ce fonds a une volatilité de 15 % », cela signifie que ses rendements annuels s'écartent typiquement d'environ 15 points de leur moyenne.

### Comment le calcule-t-on ? (en 4 étapes, sans formule)

1. On calcule la moyenne.
2. On mesure l'**écart** de chaque valeur à la moyenne (positif ou négatif).
3. On met ces écarts **au carré** (pour que les écarts négatifs ne compensent pas les positifs) et on en fait la moyenne : c'est la **variance**.
4. On prend la **racine carrée** de la variance pour revenir à l'unité d'origine : c'est l'**écart-type**.

### Le quantile : un seuil de probabilité

Le **quantile à 5 %** est la valeur en dessous de laquelle se trouvent 5 % des observations. Appliqué aux rendements, il répond à : « dans les 5 % de cas les plus défavorables, le rendement est au plus de combien ? ». C'est le principe de la **VaR** (Value at Risk).

### Exercice 0.1 : calculer un écart-type pas à pas

**Avant de coder.** Nous allons suivre les 4 étapes ci-dessus sur le fonds A, puis comparer avec la fonction toute faite de NumPy (`np.std`). Ensuite nous comparerons les fonds A et B avec un graphique : la bande grisée représente « moyenne ± 1 écart-type ».

1. Calculez à la main la moyenne, les écarts, la variance et l'écart-type du fonds A.
2. Vérifiez avec `np.mean` et `np.std`.
3. Comparez avec le fonds B, graphiquement.

<details><summary>Correction</summary>

```python
fonds_a = [4, 6, 5, 7, 3]                 # rendements annuels du fonds A sur 5 ans (en %) : régulier
fonds_b = [-5, 15, 0, 12, 3]              # rendements annuels du fonds B (en %) : irrégulier

# ---- Étape 1 : la moyenne
moyenne_a = np.mean(fonds_a)              # somme des valeurs divisée par leur nombre
print("Moyenne de A :", moyenne_a)        # 5.0

# ---- Étape 2 : l'écart de chaque année à la moyenne
ecarts_a = np.array(fonds_a) - moyenne_a  # on convertit la liste en tableau NumPy, puis on soustrait la moyenne à chaque valeur
print("Écarts à la moyenne :", ecarts_a)  # [-1.  1.  0.  2. -2.]

# ---- Étape 3 : la variance = moyenne des écarts mis au carré
carres = ecarts_a ** 2                    # chaque écart au carré : un écart de -2 devient 4, un écart de +2 devient 4 aussi
variance_a = carres.mean()                # moyenne des carrés
print("Variance de A :", variance_a)      # 2.0

# ---- Étape 4 : l'écart-type = racine carrée de la variance
ecart_type_a = np.sqrt(variance_a)        # on revient à l'unité d'origine (des %)
print("Écart-type de A :", round(ecart_type_a, 2), "%")    # environ 1.41

# ---- Vérification avec la fonction toute faite
print("np.std(A) :", round(np.std(fonds_a), 2))            # même résultat : 1.41

# ---- Comparaison A et B avec un graphique
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)       # 2 graphiques côte à côte, avec le même axe vertical
for ax, valeurs, nom in zip(axes, [fonds_a, fonds_b], ["Fonds A (régulier)", "Fonds B (irrégulier)"]):
    m, s = np.mean(valeurs), np.std(valeurs)                         # moyenne et écart-type du fonds du graphique en cours
    ax.plot(range(1, 6), valeurs, marker="o")                        # les 5 rendements annuels, reliés par une ligne
    ax.axhline(m, color="black", linestyle="--", label=f"Moyenne = {m:.0f} %")      # ligne horizontale à la moyenne
    ax.axhspan(m - s, m + s, color="orange", alpha=0.25, label=f"± 1 écart-type = {s:.1f} %")   # bande de moyenne - σ à moyenne + σ
    ax.set_title(nom)                                                # titre du graphique
    ax.set_xlabel("Année")                                           # axe horizontal
    ax.legend()                                                      # légende
axes[0].set_ylabel("Rendement annuel (%)")                           # axe vertical (une seule fois, à gauche)
plt.tight_layout()                                                   # ajuste les marges
plt.show()                                                           # affiche
```

</details>

**Ce que vous devez constater.**

- Les deux fonds ont **la même moyenne (5 %)**, mais l'écart-type de A est d'environ **1,4 %** et celui de B d'environ **7,5 %**. B est cinq fois plus « volatil » : sa moyenne cache de fortes variations.
- Sur le graphique, les points de A restent dans la bande orange ; ceux de B en sortent.

> **Petite nuance technique.** `np.std` divise par le nombre de valeurs. La fonction `.std()` de pandas divise par ce nombre moins 1 (convention pour un *échantillon*) : sur A, elle donne 1,58 au lieu de 1,41. Avec des centaines ou des milliers de valeurs, la différence disparaît ; sur 5 valeurs, elle se voit.

### Exercice 0.2 : la règle des 68 - 95 - 99,7

**Avant de coder.** Pour des valeurs en forme de cloche (loi normale), l'écart-type donne une règle pratique :

| Zone | Part des valeurs qui s'y trouvent |
|---|---|
| moyenne ± 1 écart-type | environ **68 %** (un peu plus des deux tiers) |
| moyenne ± 2 écarts-types | environ **95 %** |
| moyenne ± 3 écarts-types | environ **99,7 %** (presque tout) |

Nous allons le vérifier. Nous tirons 10 000 rendements annuels de moyenne 5 % et d'écart-type 2 %, puis nous comptons quelle part tombe dans chaque zone. L'astuce Python : une condition comme `np.abs(x - moyenne) <= sigma` donne une suite de **vrai/faux** ; la moyenne (`.mean()`) d'une suite de vrai/faux est la **proportion de vrai**.

1. Tirez 10 000 rendements (`rng.normal(5, 2, 10_000)`).
2. Calculez leur moyenne et leur écart-type.
3. Calculez la part des valeurs à ± 1, 2 et 3 écarts-types.
4. Tracez l'histogramme avec des traits verticaux à ± 1 et ± 2 écarts-types.

<details><summary>Correction</summary>

```python
x = rng.normal(5, 2, 10_000)                  # 10 000 rendements en forme de cloche : moyenne 5 %, écart-type 2 %

moyenne = x.mean()                            # moyenne observée (proche de 5)
sigma = x.std()                               # écart-type observé (proche de 2)
print(f"Moyenne = {moyenne:.2f} % | écart-type = {sigma:.2f} %")

for k in [1, 2, 3]:                           # on teste 1, puis 2, puis 3 écarts-types
    dans_la_zone = np.abs(x - moyenne) <= k * sigma      # vrai si la valeur est à moins de k écarts-types de la moyenne
    print(f"À ± {k} écart(s)-type(s) : {dans_la_zone.mean():.1%} des valeurs")   # proportion de vrai, affichée en pourcentage

plt.hist(x, bins=60, color="tab:blue", alpha=0.7)          # histogramme : 60 intervalles, couleur bleue, un peu transparente
for k, couleur in [(1, "green"), (2, "orange")]:           # on trace les limites à ± 1 puis ± 2 écarts-types
    plt.axvline(moyenne - k * sigma, color=couleur, linestyle="--")                 # trait vertical à gauche
    plt.axvline(moyenne + k * sigma, color=couleur, linestyle="--", label=f"± {k} écart(s)-type(s)")   # trait vertical à droite (avec légende)
plt.title("Rendements annuels simulés : moyenne 5 %, écart-type 2 %")   # titre
plt.xlabel("Rendement annuel (%)")                         # axe horizontal
plt.ylabel("Nombre d'observations")                        # axe vertical
plt.legend()                                               # légende
plt.show()                                                 # affiche
# Résultat : environ 68 %, 95 % et 99,7 % : la règle est vérifiée.
```

</details>

**Ce que vous devez constater.** Les pourcentages obtenus sont très proches de 68 %, 95 % et 99,7 %. **Application pratique** : un fonds de rendement moyen 5 % et de volatilité 2 % a environ 95 % de chances de finir l'année entre 1 % et 9 % (5 ± 2×2).

### Exercice 0.3 : médiane et quantiles

**Avant de coder.** La **médiane** est la valeur du milieu : 50 % des observations sont en dessous. Les **quantiles** généralisent l'idée : le quantile à 5 % est la valeur sous laquelle se trouvent 5 % des observations. `np.percentile(x, [5, 50, 95])` renvoie directement les valeurs sous lesquelles se trouvent 5 %, 50 % et 95 % des observations.

1. Calculez le quantile à 5 %, la médiane et le quantile à 95 % des rendements `x`.
2. Comparez la moyenne et la médiane.
3. Interprétez le quantile à 5 % pour un gérant.

<details><summary>Correction</summary>

```python
q5, mediane, q95 = np.percentile(x, [5, 50, 95])      # les valeurs sous lesquelles se trouvent 5 %, 50 % et 95 % des observations
print(f"Quantile à 5 % : {q5:.2f} % | médiane : {mediane:.2f} % | quantile à 95 % : {q95:.2f} %")
print(f"Moyenne : {x.mean():.2f} % | médiane : {mediane:.2f} %")    # sur une cloche symétrique, les deux sont presque identiques

print(pd.Series(x).describe().round(2))               # résumé automatique : nombre, moyenne, écart-type, minimum, quartiles, maximum
# Interprétation : dans les 5 % de cas les plus défavorables, le rendement annuel est inférieur à environ 1,7 %.
# C'est exactement l'idée de la VaR à 95 % (module 2).
# Quand une distribution est asymétrique (quelques valeurs énormes), la médiane est plus fiable que la moyenne.
```

</details>

### Exercice 0.4 : comprendre la graine aléatoire

**Avant de coder.** Créons trois générateurs : deux avec la même graine (1) et un avec une autre (2). Les deux premiers doivent produire **exactement les mêmes nombres**.

<details><summary>Correction</summary>

```python
a = np.random.default_rng(1).normal(size=3)       # 3 nombres tirés avec la graine 1
b = np.random.default_rng(1).normal(size=3)       # 3 nombres tirés à nouveau avec la graine 1
c = np.random.default_rng(2).normal(size=3)       # 3 nombres tirés avec la graine 2

print("graine 1 :", a.round(3))
print("graine 1 (bis) :", b.round(3))
print("graine 2 :", c.round(3))
print("a et b identiques ?", np.array_equal(a, b))     # True : même graine, mêmes nombres
# C'est ce qui garantit que tous les participants obtiennent les mêmes résultats, et qu'une analyse peut être refaite à l'identique.
```

</details>

# Module 1 : Probabilité conditionnelle

## Avant de coder : les idées clés

**Le contexte.** Nous simulons **100 000 investisseurs** répartis par tranche d'âge (20, 30, 40, 50, 60 et 70 ans). Chacun **souscrit** ou non à un fonds. Question : *l'âge influence-t-il la décision de souscrire ?*

**Pourquoi simuler ?** Avec 100 000 personnes, une proportion observée est très proche de la vraie probabilité. Au lieu de formules, on **compte** : c'est plus intuitif.

**Une probabilité, c'est une proportion.** Si 45 000 investisseurs sur 100 000 souscrivent, la probabilité de souscrire est de 0,45.

**Deux événements.**
- \(E\) : l'investisseur **souscrit**.
- \(F\) : l'investisseur **a 30 ans**.

**Les quatre probabilités à distinguer** (c'est le cœur du module) :

| Notation | Se lit | En clair | Comment la calculer |
|---|---|---|---|
| \(P(F)\) | probabilité de F | **la part des investisseurs qui ont 30 ans** dans toute la population | proportion de 30 ans dans l'ensemble |
| \(P(E)\) | probabilité de E | **la part des investisseurs qui souscrivent**, tous âges confondus | proportion de souscripteurs dans l'ensemble |
| \(P(E, F)\) | probabilité de E **et** F | la part des investisseurs qui **ont 30 ans ET souscrivent**, rapportée à toute la population | proportion de (30 ans et souscripteurs) dans l'ensemble |
| \(P(E \mid F)\) | probabilité de E **sachant** F | la part de **souscripteurs parmi les personnes de 30 ans uniquement** | on se restreint aux 30 ans, puis on compte les souscripteurs |

**La différence essentielle entre \(P(E,F)\) et \(P(E|F)\)** : le dénominateur. Pour \(P(E,F)\), on divise par **toute la population** ; pour \(P(E|F)\), on divise par **les seules personnes de 30 ans**. D'où la relation :

\[ P(E|F) = \frac{P(E,F)}{P(F)} \]

**Indépendance.** Si connaître l'âge ne change rien à la probabilité de souscrire, \(P(E|F) = P(E)\) : les événements sont **indépendants**. Sinon, ils sont **dépendants** (l'âge « compte »).

**Formule de Bayes** : elle permet de **retourner** une probabilité conditionnelle. Connaissant « la probabilité de souscrire sachant l'âge », on retrouve « la probabilité d'avoir 30 ans sachant que la personne a souscrit » :

\[ P(F|E) = \frac{P(E|F)\,P(F)}{P(E)} \]

## Deux astuces Python utilisées dans ce module

- **Un tableau de vrai/faux** (`True`/`False`) : `F = (ages == 30)` donne `True` pour chaque investisseur de 30 ans. La **moyenne** d'un tel tableau est la **proportion de `True`** : `F.mean()` est la part des 30 ans.
- **Tirer une décision au hasard avec une probabilité p** : `rng.random(N) < p` tire un nombre entre 0 et 1 pour chaque investisseur ; il vaut `True` avec une probabilité exactement égale à `p`.

### Exercice 1.1 : simulation dépendante

La probabilité de souscrire **dépend de l'âge** : 0,2 pour les 20 ans, 0,3 pour les 30 ans, puis 0,4, 0,5, 0,6 et 0,7. (La probabilité globale attendue est donc la moyenne des six valeurs : 0,45.)

1. Simulez 100 000 investisseurs (`ages`) et leur décision (`achat`, booléen).
2. Calculez \(P(F)\), \(P(E)\), \(P(E,F)\) et \(P(E|F)\) avec F = « a 30 ans ».
3. Comparez \(P(E|F)\) et \(P(E)\). E et F sont-ils indépendants ?

<details><summary>Correction</summary>

```python
N = 100_000                                                      # nombre d'investisseurs simulés (le _ rend le nombre plus lisible)
tranches = [20, 30, 40, 50, 60, 70]                              # les six tranches d'âge
proba_souscription = {20: 0.2, 30: 0.3, 40: 0.4, 50: 0.5, 60: 0.6, 70: 0.7}   # dictionnaire : âge -> probabilité de souscrire

# 1) Tirer l'âge de chaque investisseur au hasard, puis sa décision
ages = rng.choice(tranches, N)                                   # choisit au hasard une tranche d'âge pour chacun des N investisseurs
p_age = pd.Series(ages).map(proba_souscription).to_numpy()       # remplace chaque âge par sa probabilité de souscrire (20 -> 0.2, 30 -> 0.3...)
achat = rng.random(N) < p_age                                    # True si le tirage (entre 0 et 1) est inférieur à la probabilité : l'investisseur souscrit

# 2) Les deux événements, sous forme de tableaux de vrai/faux
E = achat                                                        # E : l'investisseur souscrit
F = (ages == 30)                                                 # F : l'investisseur a 30 ans

P_F = F.mean()                                                   # part des 30 ans dans la population
P_E = E.mean()                                                   # part des souscripteurs dans la population
P_EF = (E & F).mean()                                            # (E & F) vaut True si les DEUX sont vrais : 30 ans ET souscripteur
P_E_sachant_F = P_EF / P_F                                       # on rapporte aux seuls 30 ans : P(E|F) = P(E,F) / P(F)

print(f"P(F)   = {P_F:.4f}   (environ 1/6 = 0.1667 : les tranches sont tirées à égalité)")
print(f"P(E)   = {P_E:.4f}   (théorique : 0.45)")
print(f"P(E,F) = {P_EF:.4f}   (environ 0.1667 x 0.30 = 0.05)")
print(f"P(E|F) = {P_E_sachant_F:.4f}   (théorique : 0.30)")

# 3) Comparaison : si P(E|F) et P(E) sont égaux, F n'apporte aucune information sur E
print("Indépendants ?", np.isclose(P_E_sachant_F, P_E, atol=0.01))   # isclose : « presque égaux », à 0.01 près
```

</details>

**Ce que vous devez constater.** \(P(E|F)\) vaut environ **0,30** alors que \(P(E)\) vaut environ **0,45** : savoir que l'investisseur a 30 ans **change** la probabilité qu'il souscrive. Les événements sont **dépendants**. Remarquez aussi que \(P(E,F)\) (≈ 0,05) est **beaucoup plus petit** que \(P(E|F)\) (≈ 0,30) : le premier est rapporté à toute la population, le second aux seuls 30 ans.

### Exercice 1.2 : lire un tableau croisé

**Avant de coder.** Un **tableau croisé** (`pd.crosstab`) compte, pour chaque âge, combien d'investisseurs ont souscrit ou non. Avec l'option `normalize="index"`, chaque **ligne** est ramenée à 100 % : on lit directement, pour chaque âge, la proportion de souscripteurs, c'est-à-dire \(P(E \mid \text{âge})\).

<details><summary>Correction</summary>

```python
comptes = pd.crosstab(ages, achat)                               # nombre d'investisseurs pour chaque couple (âge, souscrit ou non)
print(comptes)                                                   # colonnes : False (ne souscrit pas) et True (souscrit)

proportions = pd.crosstab(ages, achat, normalize="index")        # chaque ligne est ramenée à 100 % : probabilités conditionnelles à l'âge
print(proportions.round(3))                                      # la colonne True donne P(souscrire | âge)
# La ligne « 30 » doit afficher environ 0.30 dans la colonne True : c'est P(E|F) de l'exercice précédent.
```

</details>

### Exercice 1.3 : visualiser la dépendance

**Avant de coder.** Un graphique en barres montre la probabilité de souscrire pour chaque âge ; une **ligne rouge horizontale** marque la probabilité globale \(P(E)\). Si l'âge n'avait aucune influence, toutes les barres atteindraient la ligne rouge.

<details><summary>Correction</summary>

```python
taux_par_age = pd.Series(achat).groupby(ages).mean()             # regroupe les décisions par âge et calcule la proportion de souscripteurs : P(E | âge)
print(taux_par_age.round(3))                                     # les six probabilités conditionnelles

taux_par_age.plot(kind="bar", title="Taux de souscription par tranche d'âge")   # barres : une par tranche d'âge
plt.axhline(P_E, color="red", linestyle="--", label=f"P(E) = {P_E:.2f}")        # ligne rouge au niveau global
plt.xlabel("Tranche d'âge")                                      # axe horizontal
plt.ylabel("P(souscription | âge)")                              # axe vertical
plt.legend()                                                     # légende
plt.show()                                                       # affiche
# Les barres montent avec l'âge et s'éloignent de la ligne rouge : l'âge influence la souscription.
```

</details>

### Exercice 1.4 : simulation indépendante

**Avant de coder.** Pour comprendre l'indépendance, refaisons la simulation avec **la même probabilité (0,45) pour tous les âges**. L'âge n'apporte alors aucune information : on doit trouver \(P(E|F) \approx P(E)\), et \(P(E,F) \approx P(E) \times P(F)\).

<details><summary>Correction</summary>

```python
achat_ind = rng.random(N) < 0.45                                 # même probabilité 0.45 pour tout le monde : l'âge n'intervient pas
E_ind = achat_ind                                                # l'événement « souscrit » dans ce nouveau monde

P_E_ind = E_ind.mean()                                           # taux global de souscription
P_EF_ind = (E_ind & F).mean()                                    # 30 ans ET souscripteur
P_E_sachant_F_ind = P_EF_ind / P_F                               # souscription parmi les seuls 30 ans

print(f"P(E)   = {P_E_ind:.4f}")
print(f"P(E|F) = {P_E_sachant_F_ind:.4f}")                       # presque identique à P(E)
print("Indépendants ?", np.isclose(P_E_sachant_F_ind, P_E_ind, atol=0.01))
print("P(E,F) vs P(E) x P(F) :", round(P_EF_ind, 4), round(P_E_ind * P_F, 4))   # égaux (à peu près) quand il y a indépendance
# Quand les événements sont indépendants, la probabilité de « E et F » est simplement le produit P(E) x P(F).
```

</details>

### Exercice 1.5 : formule de Bayes

**Avant de coder.** La formule de Bayes répond à la question « à l'envers » : parmi les **souscripteurs**, quelle est la part de personnes de 30 ans, \(P(F|E)\) ? On la calcule de deux façons :

- **par la formule** : \(P(E|F) \times P(F) / P(E)\) ;
- **directement** : on ne garde que les souscripteurs et on compte les 30 ans parmi eux.

Les deux résultats doivent coïncider, dans le cas dépendant comme dans le cas indépendant. Nous écrivons une **fonction** (`def`) pour ne pas recopier le calcul deux fois.

<details><summary>Correction</summary>

```python
def verifier_bayes(E, F):
    """Calcule P(F|E) de deux façons : par la formule de Bayes et par comptage direct."""
    P_F = F.mean()                                               # part des 30 ans
    P_E = E.mean()                                               # part des souscripteurs
    P_E_sachant_F = (E & F).mean() / P_F                         # P(E|F)
    bayes = P_E_sachant_F * P_F / P_E                            # formule de Bayes
    direct = F[E].mean()                                         # F[E] garde les 30 ans-ou-pas des seuls souscripteurs ; la moyenne donne la part de 30 ans
    return bayes, direct                                         # on renvoie les deux résultats

for nom, E_cas in [("dépendant", E), ("indépendant", E_ind)]:    # on teste les deux mondes
    b, d = verifier_bayes(E_cas, F)                              # appel de la fonction
    print(f"{nom:12s} Bayes = {b:.4f} | direct = {d:.4f} | égaux : {np.isclose(b, d)}")
# Cas dépendant : P(F|E) est plus petit que P(F) = 0.167, car les 30 ans souscrivent moins que la moyenne.
# Cas indépendant : P(F|E) est proche de P(F) : apprendre que la personne a souscrit n'apprend rien sur son âge.
```

</details>

### Exercice 1.6 : extension, rachats et régime de marché

**Avant de coder.** Un jour est de type « **stress** » avec une probabilité de 0,2, sinon « calme ». La probabilité qu'un investisseur **rachète** est 0,35 en jour de stress et 0,10 en jour calme. Question : quand on observe un rachat, quelle est la probabilité que ce soit un jour de stress ? C'est exactement le raisonnement de Bayes : on connaît \(P(\text{rachat}|\text{stress})\) et on cherche \(P(\text{stress}|\text{rachat})\).

1. Simulez 100 000 observations.
2. Calculez \(P(\text{rachat})\) globale (théorique : 0,2×0,35 + 0,8×0,10 = 0,15).
3. Par Bayes, calculez \(P(\text{stress}|\text{rachat})\). Que concluez-vous ?

<details><summary>Correction</summary>

```python
stress = rng.random(N) < 0.2                                     # True pour 20 % des observations : jour de stress
p_rachat = np.where(stress, 0.35, 0.10)                          # np.where(condition, si vrai, si faux) : 0.35 en stress, 0.10 sinon
rachat = rng.random(N) < p_rachat                                # chaque investisseur rachète avec la probabilité de son régime

P_rachat = rachat.mean()                                         # probabilité globale de rachat
P_stress = stress.mean()                                         # part des jours de stress
P_rachat_sachant_stress = rachat[stress].mean()                  # part de rachats parmi les seuls jours de stress
P_stress_sachant_rachat = P_rachat_sachant_stress * P_stress / P_rachat    # Bayes : on retourne la probabilité conditionnelle

print(f"P(rachat) = {P_rachat:.4f} (théorique 0.15)")
print(f"P(stress | rachat) = {P_stress_sachant_rachat:.4f} (théorique {0.35 * 0.2 / 0.15:.4f})")
# Conclusion : les jours de stress ne représentent que 20 % des jours,
# mais près de la moitié des rachats (47 %) surviennent ces jours-là.
# Pour une équipe de gestion : le risque de liquidité se concentre sur peu de jours.
```

</details>

## À retenir (module 1)

- Une probabilité est une **proportion** ; on peut l'estimer en **comptant** sur un grand échantillon simulé.
- \(P(E,F)\) est rapportée à **toute la population** ; \(P(E|F)\) est rapportée aux **seuls cas où F est vrai**.
- **Indépendance** : \(P(E|F) = P(E)\), et \(P(E,F) = P(E) \times P(F)\).
- **Bayes** permet de **retourner** une probabilité conditionnelle.

# Module 2 : Lois de probabilité

## Avant de coder : qu'est-ce qu'une loi de probabilité ?

Une **loi de probabilité** décrit **la forme que prennent les valeurs d'un phénomène aléatoire** : quelles valeurs sont fréquentes, lesquelles sont rares. Chaque loi a un ou plusieurs **paramètres** qui fixent sa position et sa dispersion (par exemple, pour la loi normale : la **moyenne** et l'**écart-type**).

**Notre démarche dans tout le module** :

1. on **génère** des données avec NumPy (la réalité simulée) ;
2. on trace leur **histogramme** (ce que l'on observe) ;
3. on superpose la **courbe théorique** de `scipy.stats` (ce que prévoit la loi) ;
4. on **vérifie** qu'elles coïncident.

**Astuce de tracé** : dans `plt.hist`, `density=True` met l'histogramme à la même échelle qu'une densité théorique, ce qui permet de les superposer.

## Les fonctions de `scipy.stats`, avec un exemple

Prenons des rendements annuels qui suivent une loi normale de moyenne 5 % et d'écart-type 2 % (`stats.norm`).

| Fonction | Question à laquelle elle répond | Exemple |
|---|---|---|
| `pdf(x, ...)` (densité) / `pmf(k, ...)` (masse) | « Quelle est la hauteur de la courbe, ou la probabilité exacte, en ce point ? » `pdf` pour une valeur continue (rendement), `pmf` pour un nombre entier (nombre d'ordres) | pour tracer la courbe théorique |
| `cdf(x, ...)` | « Quelle est la probabilité d'être **en dessous** de x ? » | `stats.norm.cdf(0, 5, 2)` : probabilité d'un rendement négatif |
| `sf(x, ...)` | « Quelle est la probabilité d'être **au-dessus** de x ? » (c'est 1 - `cdf`) | `stats.norm.sf(9, 5, 2)` : probabilité de dépasser 9 % |
| `ppf(q, ...)` | « Quelle est la valeur **sous laquelle** se trouve la proportion q ? » (le quantile) | `stats.norm.ppf(0.05, 5, 2)` : la VaR à 95 % |

## Quelle loi pour quel phénomène ?

| Loi | Phénomène | Paramètres | Exemple en gestion d'actifs |
|---|---|---|---|
| **Uniforme** | toutes les valeurs d'un intervalle sont équiprobables | minimum, maximum | chocs de taux équiprobables dans un scénario de stress |
| **Normale** | une valeur centrale, et de moins en moins de valeurs en s'éloignant (cloche) | moyenne, écart-type | rendements annuels d'un fonds |
| **Exponentielle** | le **temps d'attente** entre deux événements indépendants | taux λ (délai moyen = 1/λ) | délai entre deux ordres de souscription |
| **Binomiale** | le **nombre de succès** sur n essais, chacun avec une probabilité p | n, p | nombre de mois gagnants sur 10 mois |
| **Poisson** | le **nombre d'événements** dans un intervalle de temps fixé | moyenne μ | nombre d'ordres reçus dans la journée |

### Exercice 2.1 : loi uniforme (chocs équiprobables)

**Avant de coder.** Dans une loi **uniforme**, toutes les valeurs d'un intervalle ont **exactement la même chance** d'apparaître : c'est le « tirage sans préférence ». On l'utilise par exemple pour simuler des chocs de taux, en points de base, compris entre -10 et +10, sans privilégier aucune valeur. Si les valeurs sont toutes équiprobables, l'histogramme doit avoir des **barres toutes de même hauteur** (il est « plat »).

La densité théorique d'une loi uniforme sur un intervalle de largeur 20 (de -10 à 10) vaut 1/20 = 0,05 : c'est la hauteur de la ligne rouge.

1. Générez 100 000 valeurs uniformes entre -10 et 10.
2. Tracez l'histogramme.
3. Expliquez pourquoi il est plat.

<details><summary>Correction</summary>

```python
chocs = rng.uniform(-10, 10, 100_000)                            # 100 000 tirages uniformes entre -10 et 10

plt.hist(chocs, bins=50, density=True, alpha=0.6, label="Simulation")   # histogramme : 50 intervalles, normalisé pour être comparé à une densité
plt.hlines(1 / 20, -10, 10, colors="red", label="Densité théorique 1/20")   # ligne rouge à la hauteur théorique 1/(max - min) = 0.05
plt.title("Loi uniforme : chocs équiprobables")                  # titre
plt.xlabel("Choc (points de base)")                              # axe horizontal
plt.ylabel("Densité")                                            # axe vertical
plt.legend()                                                     # légende
plt.show()                                                       # affiche
# Explication : toutes les valeurs de l'intervalle ont la même densité 1/(max - min),
# donc les 50 barres ont à peu près la même hauteur, proche de la ligne rouge.
```

</details>

### Exercice 2.2 : loi normale (rendements annuels), écart-type et VaR

**Avant de coder.** La **loi normale** (ou gaussienne) est la fameuse **courbe en cloche** : beaucoup de valeurs autour de la moyenne, de moins en moins en s'en éloignant. Elle est décrite par deux paramètres : la **moyenne** (μ, le centre de la cloche) et l'**écart-type** (σ, sa largeur). Nous l'utilisons pour des rendements annuels de moyenne 5 % et d'écart-type 2 %.

Trois notions à relier :

- **Valeur centrée réduite** (ou *z-score*) : on retranche la moyenne et on divise par l'écart-type. Le résultat dit **« à combien d'écarts-types de la moyenne se situe la valeur »**. Un rendement de 9 % est à (9 - 5) / 2 = **2 écarts-types** au-dessus de la moyenne. Une fois centrées et réduites, toutes les lois normales ont la même forme : la loi normale « standard » de moyenne 0 et d'écart-type 1.
- **Probabilité de perte** : la part de la cloche située à gauche de 0 %.
- **VaR à 95 %** (Value at Risk) : le rendement **en dessous duquel on tombe dans 5 % des cas**. C'est le quantile à 5 % de la loi.

1. Générez 10 000 rendements annuels (en %) de moyenne 5 et d'écart-type 2.
2. Tracez l'histogramme et superposez la densité théorique.
3. Comparez les valeurs centrées réduites avec la loi normale standard.
4. Calculez la probabilité de perte, la probabilité de dépasser 9 %, et la VaR à 95 %.

<details><summary>Correction</summary>

```python
mu, sigma = 5, 2                                                 # moyenne et écart-type de la loi
rendements = rng.normal(mu, sigma, 10_000)                       # 10 000 rendements annuels simulés (en %)

# 2) histogramme observé + densité théorique N(5, 2)
x = np.linspace(rendements.min(), rendements.max(), 300)         # 300 points régulièrement répartis, pour tracer une courbe lisse
plt.hist(rendements, bins=50, density=True, alpha=0.6, label="Simulation")        # ce que l'on observe
plt.plot(x, stats.norm.pdf(x, mu, sigma), "r", label="N(5, 2) théorique")         # ce que prévoit la loi (hauteur de la cloche en chaque point)
plt.title("Rendements annuels simulés (%)")                      # titre
plt.xlabel("Rendement annuel (%)")                               # axe horizontal
plt.legend()                                                     # légende
plt.show()                                                       # affiche

# 3) valeurs centrées réduites : (valeur - moyenne) / écart-type
z = (rendements - mu) / sigma                                    # nombre d'écarts-types à la moyenne, pour chaque rendement
xz = np.linspace(-4, 4, 300)                                     # points de -4 à 4 pour tracer la loi standard
plt.hist(z, bins=50, density=True, alpha=0.6, label="Valeurs centrées réduites")  # histogramme des z
plt.plot(xz, stats.norm.pdf(xz), "r", label="N(0, 1)")           # loi normale standard : moyenne 0, écart-type 1 (par défaut)
plt.title("Rendements exprimés en nombre d'écarts-types")        # titre
plt.xlabel("Nombre d'écarts-types par rapport à la moyenne")     # axe horizontal
plt.legend()                                                     # légende
plt.show()                                                       # affiche

# 4) probabilités de risque
proba_perte = stats.norm.cdf(0, mu, sigma)                       # cdf : probabilité d'un rendement inférieur à 0 %
proba_depasse_9 = stats.norm.sf(9, mu, sigma)                    # sf : probabilité d'un rendement supérieur à 9 %
print(f"Probabilité de perte (< 0 %) : {proba_perte:.2%} (simulée : {(rendements < 0).mean():.2%})")
print(f"Probabilité de dépasser 9 % : {proba_depasse_9:.2%} (simulée : {(rendements > 9).mean():.2%})")

var_sim = np.percentile(rendements, 5)                           # quantile à 5 % calculé sur les données simulées
var_theo = stats.norm.ppf(0.05, mu, sigma)                       # quantile à 5 % calculé par la loi (ppf)
print(f"VaR 95 % simulée = {var_sim:.2f} %, théorique = {var_theo:.2f} %")
# Lecture : dans 5 % des cas, le rendement annuel est inférieur à environ 1,7 %. La probabilité de perte est très faible (0,6 %)
# car la moyenne (5 %) est à 2,5 écarts-types de zéro.
```

</details>

### Exercice 2.3 : loi exponentielle (délai entre deux ordres)

**Avant de coder.** La loi **exponentielle** modélise le **temps d'attente** avant le prochain événement, quand les événements arrivent au hasard et indépendamment les uns des autres (ordres de souscription, incidents...). Son paramètre λ est le **taux d'arrivée** : avec λ = 1 ordre par heure, le délai **moyen** est de 1/λ = 1 heure. Particularité : les **petits délais sont les plus probables** et les très longs délais sont rares, d'où une courbe qui descend.

Dans SciPy, on donne le paramètre `scale = 1/λ`, c'est-à-dire le délai moyen.

1. Tracez la densité exponentielle de λ = 1 entre 0 et 10 heures.
2. Interprétez-la.
3. Calculez la probabilité d'attendre **plus de 2 heures**, et vérifiez par simulation.

<details><summary>Correction</summary>

```python
x = np.linspace(0, 10, 300)                                      # 300 durées de 0 à 10 heures
plt.plot(x, stats.expon.pdf(x, scale=1), label="Exponentielle (λ = 1)")   # densité : scale = 1/λ = délai moyen
plt.title("Délai entre deux ordres (heures)")                    # titre
plt.xlabel("Heures")                                             # axe horizontal
plt.ylabel("Densité")                                            # axe vertical
plt.legend()                                                     # légende
plt.show()                                                       # affiche
# Interprétation : un délai court est le plus probable ; plus le délai est long, plus il devient rare.

p_theo = stats.expon.sf(2, scale=1)                              # sf : probabilité que le délai dépasse 2 heures
delais = rng.exponential(scale=1, size=100_000)                  # 100 000 délais simulés, de moyenne 1 heure
print(f"Délai moyen simulé : {delais.mean():.2f} h (théorique : 1 h)")
print(f"P(délai > 2 h) théorique = {p_theo:.4f}, simulée = {(delais > 2).mean():.4f}")   # environ 13,5 %
# Environ 1 délai sur 7 dépasse 2 heures, alors que le délai moyen n'est que d'1 heure.
```

</details>

### Exercice 2.4 : loi binomiale (mois gagnants)

**Avant de coder.** La loi **binomiale** compte le **nombre de succès** sur un nombre fixé d'essais indépendants, chacun ayant la même probabilité de succès. Ici, un « essai » est un mois, et le « succès » est un mois de performance positive. Paramètres : **n** (nombre d'essais, ici 10 mois) et **p** (probabilité de succès à chaque essai, ici 0,5). Le nombre moyen de succès est n × p = 5.

Comme le résultat est un **nombre entier** (0, 1, 2... 10), on utilise la **PMF** (probabilité de chaque valeur exacte) et on la trace avec des barres.

1. Tracez la PMF du nombre de mois gagnants sur 10 mois.
2. Interprétez la valeur la plus probable.
3. Calculez la probabilité d'avoir **au moins 7** mois gagnants.

<details><summary>Correction</summary>

```python
n, p = 10, 0.5                                                   # 10 essais (mois), probabilité 0.5 de succès à chaque essai
k = np.arange(0, n + 1)                                          # nombre de mois gagnants possibles : 0, 1, 2, ... 10

plt.bar(k, stats.binom.pmf(k, n, p))                             # une barre par valeur ; hauteur = probabilité exacte de cette valeur
plt.title("Nombre de mois gagnants sur 10 (p = 0,5)")            # titre
plt.xlabel("Nombre de mois gagnants")                            # axe horizontal
plt.ylabel("Probabilité")                                        # axe vertical
plt.show()                                                       # affiche

mode = k[np.argmax(stats.binom.pmf(k, n, p))]                    # np.argmax : position de la plus haute barre ; on retrouve la valeur correspondante
print("Valeur la plus probable :", mode)                         # 5 (= n x p) : 5 mois gagnants sur 10 est le résultat le plus fréquent
print("P(au moins 7 mois gagnants) =", round(stats.binom.sf(6, n, p), 4))   # sf(6) = P(X > 6) = P(X >= 7) : environ 17 %
# Même avec un fonds « à pile ou face », avoir 7 mois gagnants ou plus sur 10 arrive environ 1 fois sur 6 :
# une belle série ne prouve pas à elle seule la compétence d'un gérant.
```

</details>

### Exercice 2.5 : loi de Poisson (ordres par jour)

**Avant de coder.** La loi de **Poisson** compte le **nombre d'événements** survenant dans un intervalle de temps fixé (une journée), quand ils arrivent au hasard et indépendamment : ordres reçus, appels au support, incidents d'exécution. Son seul paramètre est la **moyenne μ**. Autre particularité : son **écart-type est la racine carrée de la moyenne**. Pour μ = 500, l'écart-type vaut √500 ≈ **22** ordres : d'un jour à l'autre, le nombre d'ordres varie typiquement de ± 22 autour de 500, et il est quasi certain de rester entre environ 430 et 570 (± 3 écarts-types), d'où l'intervalle 400-600 pour le graphique.

1. Tracez la PMF de Poisson (moyenne 500) entre 400 et 600.
2. Expliquez le type de phénomène modélisé.
3. Calculez la probabilité de recevoir **plus de 550 ordres** un jour donné.

<details><summary>Correction</summary>

```python
mu_ordres = 500                                                  # nombre moyen d'ordres par jour
x = np.arange(400, 601)                                          # nombres d'ordres possibles à afficher : de 400 à 600

plt.bar(x, stats.poisson.pmf(x, mu_ordres), width=1.0)           # barres : probabilité de recevoir exactement x ordres
plt.title("Nombre d'ordres reçus par jour (Poisson, moyenne 500)")   # titre
plt.xlabel("Nombre d'ordres")                                    # axe horizontal
plt.ylabel("Probabilité")                                        # axe vertical
plt.show()                                                       # affiche

print("Écart-type théorique :", round(np.sqrt(mu_ordres), 1))    # racine carrée de la moyenne : environ 22
print("P(> 550 ordres) =", round(stats.poisson.sf(550, mu_ordres), 4))     # sf : probabilité de dépasser 550 : environ 1,3 %
# Phénomène modélisé : nombre d'événements indépendants dans un intervalle de temps fixé.
# 550 ordres, c'est 50 de plus que la moyenne, soit un peu plus de 2 écarts-types : un jour rare (environ 1 jour sur 80).
```

</details>

## À retenir (module 2)

- Une **loi** décrit la forme des valeurs ; ses **paramètres** fixent son centre et sa dispersion.
- L'**écart-type** donne la largeur de la cloche (loi normale) : environ 95 % des valeurs sont à ± 2 écarts-types de la moyenne.
- `pdf`/`pmf` : valeur exacte ; `cdf` : probabilité d'être **en dessous** ; `sf` : probabilité d'être **au-dessus** ; `ppf` : **quantile** (VaR).
- Chaque loi correspond à un type de phénomène : **normale** (rendements), **exponentielle** (délais), **binomiale** (nombre de succès sur n essais), **Poisson** (nombre d'événements par intervalle de temps).

# Module 3 : Mini-projet, risque de liquidité (rachats)

## Avant de coder : le problème

Votre responsable de gestion veut connaître **la probabilité qu'un jour donné, plus de la moitié des ordres soient des rachats**. Un tel jour met la liquidité du fonds sous tension : il faut vendre des actifs pour payer les porteurs.

**Le modèle, en deux étages** (on combine deux lois du module 2) :

1. **Combien d'ordres arrivent dans la journée ?** Loi de **Poisson** de moyenne 500.
2. **Parmi ces ordres, combien sont des rachats ?** Chaque ordre est un rachat avec une probabilité de 0,45 : loi **binomiale**.

**Deux méthodes pour estimer la probabilité** :

- **par simulation** : on joue 100 000 journées et on compte la part de jours où les rachats dépassent 50 % des ordres ;
- **par le calcul théorique** : avec exactement 500 ordres, la probabilité d'avoir plus de 250 rachats se lit avec `stats.binom.sf(250, 500, 0.45)`.

**Livrable** : 1) la simulation, 2) la probabilité simulée, 3) la comparaison avec la valeur théorique, 4) un histogramme et 3 lignes de commentaire.

**Grille** : modèle correct /6, simulation reproductible /4, comparaison théorie/simulation /4, graphique lisible /3, commentaire /3.

### Mini-projet

Réalisez la simulation, la comparaison et le commentaire.

<details><summary>Correction</summary>

```python
jours = 100_000                                                  # nombre de journées simulées
ordres = rng.poisson(500, jours)                                 # étage 1 : nombre d'ordres reçus chaque jour (loi de Poisson de moyenne 500)
rachats = rng.binomial(ordres, 0.45)                             # étage 2 : parmi les ordres de chaque jour, nombre de rachats (probabilité 0.45 par ordre)
part_rachats = rachats / ordres                                  # part de rachats dans les ordres de chaque journée

p_sim = (part_rachats > 0.5).mean()                              # part des journées où les rachats dépassent la moitié des ordres
p_theo = stats.binom.sf(250, 500, 0.45)                          # théorie pour exactement 500 ordres : P(plus de 250 rachats)

print(f"P(part de rachats > 50 %) simulée = {p_sim:.4f}")
print(f"P(rachats > 250 | 500 ordres) théorique = {p_theo:.4f}")

plt.hist(part_rachats, bins=60, density=True, alpha=0.7)         # histogramme des parts de rachats observées
plt.axvline(0.5, color="red", linestyle="--", label="Seuil 50 %")    # trait rouge : le seuil de tension
plt.title("Part de rachats dans les ordres du jour")             # titre
plt.xlabel("Part de rachats")                                    # axe horizontal
plt.legend()                                                     # légende
plt.show()                                                       # affiche
# Commentaire :
# 1) La part de rachats se concentre autour de 45 %, avec une dispersion de quelques points (environ 2 points d'écart-type).
# 2) Dépasser 50 % arrive environ 1 jour sur 90 : rare mais pas négligeable sur une année de 250 jours (2 à 3 jours).
# 3) Les deux méthodes donnent des ordres de grandeur proches (le nombre d'ordres varie en simulation, fixé à 500 dans la théorie) :
#    ce risque justifie un suivi de liquidité régulier.
```

</details>

# Module 4 : QCM de validation

1. \(P(E|F)\) se calcule par : a) \(P(E)\times P(F)\) b) \(P(E,F)/P(F)\) c) \(P(F)/P(E)\) d) \(P(E)+P(F)\)
2. Deux événements sont indépendants si : a) \(P(E|F)=P(E)\) b) \(P(E,F)=0\) c) \(P(E)=P(F)\) d) \(P(E|F)=1\)
3. Deux fonds ont le même rendement moyen. Le premier a un écart-type de 2 %, le second de 10 %. Que peut-on dire ? a) ils ont le même risque b) le second est plus volatil et plus imprévisible c) le premier est moins performant d) le second a une meilleure performance
4. Pour une loi normale, quelle part des valeurs se trouve à moins de 2 écarts-types de la moyenne ? a) environ 50 % b) environ 68 % c) environ 95 % d) 100 %
5. Pourquoi l'histogramme d'une loi uniforme est-il plat ? a) l'échantillon est trop petit b) toutes les valeurs ont la même densité c) NumPy l'impose d) la moyenne est nulle
6. `stats.norm.ppf(0.05, 5, 2)` donne : a) la densité en 0,05 b) le quantile à 5 % (type VaR) c) la probabilité cumulée en 0,05 d) l'écart-type
7. La loi exponentielle modélise : a) un nombre d'événements par jour b) un délai entre deux événements c) un nombre de succès sur n essais d) une moyenne
8. La valeur la plus probable d'une binomiale (n = 10, p = 0,5) est : a) 0 b) 3 c) 5 d) 10
9. La loi de Poisson modélise : a) un nombre d'événements dans un intervalle fixe b) un délai d'attente c) une somme de rendements d) un quantile
10. Que fait `stats.poisson.sf(550, 500)` ? a) \(P(X=550)\) b) \(P(X\le 550)\) c) \(P(X>550)\) d) le quantile à 550

<details><summary>Correction</summary>

**Corrigé** : 1-b, 2-a, 3-b, 4-c, 5-b, 6-b, 7-b, 8-c, 9-a, 10-c.

</details>

## Bonnes pratiques

- Fixer une **graine** pour la reproductibilité.
- **Comparer toujours simulation et théorie** pour valider un modèle.
- Utiliser `density=True` pour superposer histogramme et densité.
- Distinguer `pdf`/`pmf` (valeur exacte), `cdf` (jusqu'à), `sf` (au-delà), `ppf` (quantile).
- Ne pas se contenter de la moyenne : regarder **l'écart-type** (le risque) et les **quantiles** (les cas extrêmes).
- Les rendements réels ont souvent des **queues plus épaisses** que la loi normale (davantage de jours extrêmes) : une VaR calculée avec la loi normale peut **sous-estimer** le risque.

## Extensions possibles

- Loi de Student et loi log-normale pour les rendements.
- Test d'indépendance du khi-deux (`stats.chi2_contingency`) entre âge et souscription.
- Théorème central limite : somme de rendements journaliers.
- Estimation de VaR historique à partir de vraies valeurs liquidatives.
