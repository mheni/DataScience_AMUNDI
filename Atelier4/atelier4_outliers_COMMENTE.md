# Atelier 4 : Détection et traitement des outliers dans les données de gestion d'actifs (version expliquée et commentée)

**Public** : participants gérants d'actifs, analystes, risk managers, équipes qualité de données (niveau débutant à intermédiaire)
**Durée** : 1 journée (environ 6 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : Atelier 1 (pandas), Atelier 2 (moyenne, écart-type, lois de probabilité), Atelier 3 (séries temporelles)

**Contexte fil rouge** : dans un gérant d'actifs, **une seule donnée aberrante** (une VL mal saisie, un encours dans la mauvaise unité, un ticket de souscription erroné) peut fausser une moyenne, une volatilité, un ratio de Sharpe ou un classement de fonds. Cet atelier apprend à **les détecter**, à **décider** s'il s'agit d'une erreur ou d'un événement réel, puis à **les traiter**.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les seuils (2σ, 1,5×IQR, 3,5 en score robuste) sont des conventions pédagogiques à adapter à chaque jeu de données.

## Comment lire cet atelier

- **Avant chaque code** : un encadré « Avant de coder » explique l'idée avec des mots simples et un exemple de gestion d'actifs.
- **Dans chaque code** : chaque ligne importante est commentée (le texte après `#` dit ce que fait la ligne).
- **Après chaque code** : une rubrique « Ce que vous devez constater » donne la lecture du résultat.

## Objectifs pédagogiques

1. Mesurer l'impact d'un outlier sur la moyenne, l'écart-type et un histogramme.
2. Implémenter `reject_outliers` (médiane ± 2σ) et comprendre sa limite : l'écart-type est lui-même faussé par l'outlier.
3. Comparer plusieurs méthodes : écart-type, IQR (Tukey), MAD (score robuste), winsorisation.
4. Expliquer pourquoi la médiane est plus robuste que la moyenne.
5. Détecter les VL erronées dans une série temporelle (filtre de Hampel, test d'aller-retour).
6. Distinguer une erreur de donnée d'un événement de marché réel.
7. Détecter des anomalies par classe d'actifs (`groupby`, `transform`) et choisir un traitement : supprimer, corriger, plafonner ou signaler.
8. Produire un rapport de qualité de données exportable.

## Glossaire : les mots à connaître

| Mot | Signification simple | Exemple en gestion d'actifs |
|---|---|---|
| **Outlier** (valeur aberrante, atypique) | une valeur très éloignée des autres | un ticket de souscription de 1 milliard d'euros parmi des tickets de 27 000 € |
| **Erreur de donnée** | un outlier dû à une faute (saisie, unité, décimale) : à corriger | une VL multipliée par 10 |
| **Événement réel** | un outlier authentique (krach, gros client institutionnel) : à **conserver** | une baisse de -10 % un jour de crise |
| **Moyenne** | la somme des valeurs divisée par leur nombre : **sensible** aux valeurs extrêmes | |
| **Médiane** | la valeur du milieu quand on trie : **peu sensible** aux valeurs extrêmes | |
| **Écart-type (σ)** | la dispersion typique autour de la moyenne (vu à l'atelier 2) : **lui aussi sensible** aux extrêmes | |
| **Quartiles Q1 et Q3** | les valeurs sous lesquelles se trouvent 25 % puis 75 % des observations | |
| **IQR** (écart interquartile) | la distance entre Q3 et Q1 : la largeur de la zone qui contient la moitié centrale des valeurs | la « boîte » d'une boîte à moustaches |
| **MAD** | l'écart **médian** à la médiane : une alternative robuste à l'écart-type | |
| **Score robuste** | à combien de « MAD » une valeur s'écarte de la médiane | un score supérieur à 3,5 : valeur suspecte |
| **Faux positif** | une valeur normale signalée à tort comme anormale | un fonds légitime marqué « à vérifier » |
| **Effet de masquage** | des outliers qui en cachent d'autres en gonflant les indicateurs de dispersion | |
| **Winsorisation** | ramener les valeurs extrêmes à une borne au lieu de les supprimer | plafonner aux percentiles 1 % et 99 % |
| **Règle métier** | une contrainte logique du métier, indépendante des statistiques | un encours ne peut pas être négatif |

## Fil rouge avec les ateliers précédents

| Atelier | Notion | Reprise |
|---|---|---|
| 1 | `groupby`, `merge`, filtres booléens | détection par classe d'actifs |
| 2 | moyenne, **écart-type**, loi normale, quantiles | intervalle ± 2σ, probabilité de faux positifs |
| 3 | rendements, volatilité, drawdown | impact d'une VL erronée sur le risque |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place | 10 min |
| 1 | Impact d'un outlier sur les statistiques | 55 min |
| 2 | Méthodes de détection et traitement | 95 min |
| 3 | Outliers dans une série de VL | 80 min |
| 4 | Outliers dans un univers de fonds | 60 min |
| 5 | Mini-projet : rapport de qualité de données | 40 min |
| 6 | QCM et bilan | 20 min |

# Module 0 : Mise en place

## Avant de coder

Nous chargeons les outils habituels (voir l'atelier 2). Rappel : la **graine aléatoire** (`seed = 42`) garantit que tous les participants obtiennent exactement les mêmes nombres. Nouveauté : `stats.median_abs_deviation` (SciPy) calcule la **MAD**, un indicateur de dispersion robuste que nous utiliserons plus loin.

```python
import numpy as np                   # NumPy : tirages aléatoires et calcul sur des tableaux de nombres
import pandas as pd                  # pandas : tableaux de données et séries temporelles
import matplotlib.pyplot as plt      # matplotlib : graphiques
from scipy import stats              # SciPy : median_abs_deviation (la MAD) et lois de probabilité

rng = np.random.default_rng(42)      # générateur de hasard avec la graine 42 : résultats reproductibles
```

# Module 1 : Impact d'un outlier

## Avant de coder : pourquoi un seul outlier pose problème

**Une image.** Dix personnes dans une pièce gagnent chacune environ 27 000 € par an. Un milliardaire entre dans la pièce. Le **revenu moyen** de la pièce passe à des dizaines de millions d'euros : il ne représente plus personne. Mais le **revenu médian** (celui de la personne « du milieu » quand on classe tout le monde) reste autour de 27 000 €. **La moyenne est sensible aux valeurs extrêmes, la médiane ne l'est presque pas.**

**Notre cas.** On analyse le montant des **tickets de souscription** de 10 000 clients. La plupart suivent une loi normale de moyenne **27 000 €** et d'écart-type **15 000 €** (rappel : environ 95 % des tickets sont à moins de 2 écarts-types de la moyenne, donc entre -3 000 € et 57 000 €). Une saisie erronée ajoute **un ticket d'un milliard d'euros**.

> Une loi normale produit quelques montants **négatifs**, irréalistes pour un ticket. On les conserve ici : c'est une première anomalie que vous pourrez signaler à l'exercice 2.4.

### Exercice 1.1 : génération des données

**Avant de coder.** `rng.normal(moyenne, écart-type, nombre)` tire des valeurs en forme de cloche. `np.append(tableau, [valeur])` ajoute une valeur à la fin d'un tableau.

1. Générez 10 000 montants suivant une loi normale (moyenne 27 000, écart-type 15 000).
2. Ajoutez un montant aberrant de 1 000 000 000.
3. Affichez le nombre de valeurs et le maximum.

<details><summary>Correction</summary>

```python
montants = rng.normal(27000, 15000, 10000)       # 10 000 tickets « normaux » : moyenne 27 000 €, écart-type 15 000 €
montants = np.append(montants, [1_000_000_000])   # on ajoute à la fin un ticket erroné : 1 milliard d'euros

print(len(montants))              # nombre de valeurs : 10 001
print(f"{montants.max():,.0f}")   # le plus grand montant : c'est l'outlier (séparateurs de milliers pour la lisibilité)
```

</details>

### Exercice 1.2 : histogramme

**Avant de coder.** Un histogramme découpe l'axe des montants en intervalles et compte les valeurs de chaque intervalle (voir l'atelier 2.bis). Tracez-le et observez.

<details><summary>Correction</summary>

```python
plt.hist(montants, bins=50)                         # histogramme avec 50 intervalles
plt.title("Tickets de souscription avec un outlier")    # titre
plt.xlabel("Montant (EUR)")                         # axe horizontal : le montant
plt.show()                                          # affiche
# Constat : l'axe des x s'étend jusqu'à 1 milliard, donc toute la distribution réelle
# est écrasée dans une seule barre et devient illisible.
```

</details>

**Ce que vous devez constater** : une seule barre, collée à gauche, et une valeur isolée très loin à droite. Pour voir la forme réelle des données, il faudrait retirer l'outlier ou changer d'échelle.

### Exercice 1.3 : impact sur les statistiques

**Avant de coder.** On compare trois indicateurs **avec** et **sans** l'outlier : moyenne, médiane et écart-type. `montants[:-1]` signifie « tous les éléments sauf le dernier », c'est-à-dire sans l'outlier.

<details><summary>Correction</summary>

```python
avec = pd.Series(montants)                          # série avec l'outlier
sans = pd.Series(montants[:-1])                     # série sans le dernier élément (l'outlier)

comparaison = pd.DataFrame({                        # tableau comparatif
    "avec_outlier": [avec.mean(), avec.median(), avec.std()],      # moyenne, médiane, écart-type avec l'outlier
    "sans_outlier": [sans.mean(), sans.median(), sans.std()],      # idem sans l'outlier
}, index=["moyenne", "médiane", "écart_type"])      # noms des lignes
print(comparaison.round(0))                         # arrondi à l'unité
# La moyenne passe d'environ 27 000 à plus de 120 000 ; l'écart-type explose (plus de 10 millions).
# La médiane ne bouge presque pas.
```

</details>

**Ce que vous devez constater** : un seul ticket sur 10 001 multiplie la moyenne par 4,7 et l'écart-type par 660. La médiane reste à 26 800 environ. **Conséquence importante** : toute méthode de détection fondée sur la moyenne et l'écart-type est elle-même faussée par l'outlier qu'elle cherche.

# Module 2 : Méthodes de détection et traitement

## Avant de coder : les quatre méthodes

| Méthode | Principe | Seuil usuel | Point faible |
|---|---|---|---|
| **Règle ± kσ** | on garde les valeurs situées à moins de k écarts-types de la médiane | k = 2 ou 3 | σ est gonflé par les outliers : **effet de masquage** |
| **IQR (méthode de Tukey)** | on calcule Q1 et Q3 ; une valeur est suspecte si elle est plus de 1,5 IQR en dehors de [Q1 ; Q3]. C'est la règle de la **boîte à moustaches** | 1,5 | signale environ 1 % de valeurs normales (**faux positifs**) |
| **MAD (score robuste)** | on mesure l'écart de chaque valeur à la médiane, en unités de MAD. La MAD, multipliée par 1,4826, est comparable à un écart-type pour une cloche, mais **ne se laisse pas influencer** par les extrêmes | 3,5 | un peu moins intuitive |
| **Winsorisation** | on **plafonne** les valeurs extrêmes aux percentiles 1 % et 99 % au lieu de les supprimer | 1 % / 99 % | modifie les données réelles |

**Qu'est-ce que la MAD ?** On calcule d'abord la médiane. Puis on mesure la **distance de chaque valeur à la médiane**. La **MAD** est la **médiane** de ces distances. Comme elle repose uniquement sur des médianes, un milliard de plus ou de moins ne la change presque pas.

**Faux positif et faux négatif.** Une méthode de détection peut se tromper de deux façons : signaler à tort une valeur normale (**faux positif**) ou laisser passer une vraie anomalie (**faux négatif**, c'est ce qui arrive avec le masquage). Il faut choisir un seuil qui équilibre les deux, selon le coût d'une erreur dans votre contexte.

### Exercice 2.1 : la fonction `reject_outliers`

**Avant de coder.** On écrit une **fonction** (`def`) qui garde seulement les valeurs comprises entre `médiane - m × σ` et `médiane + m × σ`. Le paramètre `m` vaut 2 par défaut : on garde ce qui est à moins de 2 écarts-types de la médiane. Le **masque booléen** `(data >= bas) & (data <= haut)` donne `True` pour les valeurs à garder ; `data[masque]` les extrait.

Implémentez `reject_outliers(data, m=2)`, appliquez-la à `montants`, tracez l'histogramme et recalculez la moyenne.

<details><summary>Correction</summary>

```python
def reject_outliers(data, m=2):
    """Garde les valeurs comprises entre [médiane - m*sigma ; médiane + m*sigma]."""
    data = np.asarray(data)                      # on s'assure de travailler sur un tableau NumPy
    mediane = np.median(data)                    # le centre (robuste) des données
    sigma = np.std(data)                         # l'écart-type : attention, il est influencé par les outliers
    bas, haut = mediane - m * sigma, mediane + m * sigma      # les deux bornes de l'intervalle accepté
    return data[(data >= bas) & (data <= haut)]  # on garde les valeurs dans l'intervalle

nettoyes = reject_outliers(montants)             # on applique la fonction aux tickets
print(len(montants), "->", len(nettoyes))        # combien de valeurs avant et après
print("Moyenne avant :", round(montants.mean()), "| après :", round(nettoyes.mean()))

plt.hist(nettoyes, bins=50)                      # histogramme après nettoyage
plt.title("Tickets après reject_outliers")       # titre
plt.xlabel("Montant (EUR)")                      # axe horizontal
plt.show()                                       # affiche
```

</details>

**Ce que vous devez constater** : une seule valeur a été retirée (le milliard), la moyenne retombe à environ 27 000 € et l'histogramme redevient une jolie cloche. La fonction semble donc efficace... mais l'exercice suivant montre sa faiblesse.

### Exercice 2.2 : la limite de la règle ± 2σ (l'effet de masquage)

**Avant de coder.** Calculons l'écart-type **avec** l'outlier : il est énorme, donc l'intervalle « médiane ± 2σ » devient gigantesque, et presque tout y entre. Ajoutons ensuite trois anomalies **plus modérées** (250 000, 300 000 et -150 000), clairement aberrantes pour un ticket, et regardons si la règle les détecte.

1. Quelle est la valeur de σ calculée sur `montants` ? Quel est l'intervalle accepté ?
2. Ajoutez les trois anomalies modérées et appliquez `reject_outliers`. Sont-elles détectées ?

<details><summary>Correction</summary>

```python
sigma_contamine = np.std(montants)                # écart-type calculé AVEC l'outlier
mediane = np.median(montants)                     # médiane
print(f"sigma = {sigma_contamine:,.0f}")          # environ 10 millions
print(f"intervalle = [{mediane - 2*sigma_contamine:,.0f} ; {mediane + 2*sigma_contamine:,.0f}]")   # de -20 millions à +20 millions

donnees = np.append(montants, [250_000, 300_000, -150_000])        # on ajoute trois anomalies modérées
restantes = reject_outliers(donnees)                               # on applique la règle ± 2σ
print("Anomalies modérées encore présentes :", [v for v in (250_000, 300_000, -150_000) if v in restantes])
# Elles ne sont PAS détectées : l'écart-type gonflé par l'outlier masque les autres anomalies.
# On parle d'effet de masquage.
```

</details>

**Ce que vous devez constater** : l'intervalle accepté va de **-20 millions à +20 millions d'euros** : un ticket de 300 000 € passe inaperçu. **Un outlier géant masque tous les autres** parce qu'il gonfle l'écart-type. C'est pourquoi on préfère des indicateurs **robustes** (IQR, MAD).

### Exercice 2.3 : comparer quatre méthodes

**Avant de coder.** On écrit quatre fonctions, chacune renvoyant un **masque** (un tableau de vrai/faux : `True` = valeur suspecte) :

1. `masque_sigma` : règle ± 2σ (comme précédemment) ;
2. `masque_iqr` : Q1 et Q3 par `np.percentile`, puis intervalle [Q1 - 1,5 IQR ; Q3 + 1,5 IQR] ;
3. `masque_mad` : score robuste = |valeur - médiane| / MAD (normalisée), suspect si supérieur à 3,5 ;
4. `masque_iteratif` : on applique ± 3σ, on **retire** les valeurs suspectes, on **recalcule** σ sur ce qui reste, et on recommence jusqu'à stabilité (cela démasque les anomalies cachées derrière les plus grosses).

On compare ensuite le **nombre de valeurs signalées** et le **nombre d'anomalies réelles retrouvées** (sur les 4 injectées).

<details><summary>Correction</summary>

```python
def masque_sigma(x, m=2):
    x = np.asarray(x); med, s = np.median(x), np.std(x)         # médiane et écart-type
    return (x < med - m * s) | (x > med + m * s)                # vrai si hors de médiane ± m écarts-types

def masque_iqr(x, k=1.5):
    x = np.asarray(x)
    q1, q3 = np.percentile(x, [25, 75])                         # 1er et 3e quartiles
    iqr = q3 - q1                                               # écart interquartile : largeur de la zone centrale
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)              # vrai si en dehors des « moustaches »

def masque_mad(x, seuil=3.5):
    x = np.asarray(x)
    mad = stats.median_abs_deviation(x, scale="normal")         # MAD ramenée à l'échelle d'un écart-type
    return np.abs(x - np.median(x)) / mad > seuil               # score robuste supérieur au seuil

def masque_iteratif(x, m=3):
    x = np.asarray(x)
    garde = np.ones(len(x), dtype=bool)                         # au départ, on garde toutes les valeurs (True = conservée)
    while True:                                                 # on répète jusqu'à stabilité
        med, s = np.median(x[garde]), np.std(x[garde])          # médiane et écart-type des seules valeurs conservées
        nouveau = (x >= med - m * s) & (x <= med + m * s) & garde   # on garde ce qui est dans l'intervalle ET déjà conservé
        if nouveau.sum() == garde.sum():                        # plus aucune valeur retirée : on s'arrête
            break
        garde = nouveau                                         # sinon on continue avec le nouveau jeu
    return ~garde                                               # ~ inverse : True pour les valeurs retirées

anomalies = np.array([250_000, 300_000, -150_000, 1_000_000_000])   # les 4 anomalies que l'on a injectées
resultats = {}
for nom, f in [("sigma_2", masque_sigma), ("IQR_1.5", masque_iqr),
               ("MAD_3.5", masque_mad), ("iteratif_3sigma", masque_iteratif)]:   # on teste les 4 méthodes
    m = f(donnees)                                              # masque de la méthode
    resultats[nom] = {"nb_outliers": int(m.sum()),              # nombre total de valeurs signalées
                      "anomalies_reperees": int(np.isin(anomalies, donnees[m]).sum())}   # combien des 4 anomalies réelles sont retrouvées
print(pd.DataFrame(resultats).T)
# sigma_2 : seulement l'outlier géant. IQR : repère les 4 mais signale aussi environ 1 % de valeurs normales
# (faux positifs, environ 1 %). MAD : repère les 4 avec peu de faux positifs. Itératif : repère les 4 mais
# supprime davantage de valeurs normales qu'un seuil robuste.
```

</details>

**Ce que vous devez constater**

| Méthode | Valeurs signalées | Anomalies réelles retrouvées (sur 4) |
|---|---|---|
| ± 2σ | 1 | 1 |
| IQR | 99 | 4 |
| MAD | 10 | 4 |
| ± 3σ itératif | 40 | 4 |

La **MAD** est le meilleur compromis : elle retrouve les 4 anomalies en ne signalant que 10 valeurs (donc très peu de faux positifs). L'IQR retrouve tout mais signale 99 valeurs, dont la plupart sont normales.

### Exercice 2.4 : traiter plutôt que supprimer

**Avant de coder.** Détecter ne suffit pas : il faut **décider quoi faire**. Trois traitements possibles :

| Traitement | Quand l'utiliser |
|---|---|
| **Supprimer** | la donnée est manifestement erronée (un milliard d'euros saisi par erreur) |
| **Plafonner (winsoriser)** | on veut garder la ligne tout en limitant l'influence de l'extrême (calcul d'une moyenne de gamme) |
| **Signaler** | le cas est ambigu (gros ticket institutionnel légitime ?) : à faire valider par le métier |

`np.clip(tableau, bas, haut)` ramène chaque valeur trop petite à `bas` et chaque valeur trop grande à `haut`.

1. Winsorisez `donnees` aux percentiles 1 % et 99 % et comparez moyenne et écart-type.
2. Signalez les montants négatifs (règle métier) : combien y en a-t-il ?

<details><summary>Correction</summary>

```python
bas, haut = np.percentile(donnees, [1, 99])               # valeurs sous lesquelles se trouvent 1 % et 99 % des données
winsorise = np.clip(donnees, bas, haut)                   # ramène les extrêmes aux bornes
print(f"Moyenne brute : {donnees.mean():,.0f} | winsorisée : {winsorise.mean():,.0f}")
print(f"Écart-type brut : {donnees.std():,.0f} | winsorisé : {winsorise.std():,.0f}")

negatifs = donnees < 0                                     # règle métier : un ticket de souscription est positif
print("Montants négatifs :", int(negatifs.sum()))          # nombre de montants négatifs

# Supprimer : donnée manifestement erronée (milliard d'euros saisi par erreur).
# Plafonner : on veut garder la ligne et limiter l'influence (ex. calcul de moyenne de gamme).
# Signaler : cas ambigu (gros ticket institutionnel légitime ?) à faire valider par le métier.
```

</details>

**Ce que vous devez constater** : la winsorisation ramène la moyenne d'environ 126 000 € à environ 27 000 € et l'écart-type de 10 millions à 15 000 € : les statistiques redeviennent cohérentes **sans perdre de lignes**. Il y a aussi **383 montants négatifs** : cette anomalie, due à la loi normale, est détectée par une simple règle métier, pas par les statistiques.

### Exercice 2.5 : pourquoi la médiane est plus robuste

**Avant de coder.** La médiane est la valeur du milieu : tant que **moins de la moitié des données** est corrompue, elle ne bouge presque pas. On dit que son **point de rupture** est de 50 %. La moyenne, elle, bouge dès le premier outlier. Vérifions en corrompant 0, 1, 10 puis 100 valeurs (remplacées par 1 milliard).

<details><summary>Correction</summary>

```python
base = montants[:-1].copy()                                 # les 10 000 tickets normaux (sans l'outlier initial)
lignes = []
for k in [0, 1, 10, 100]:                                   # nombre de valeurs corrompues
    x = base.copy()                                         # on repart des données saines
    x[:k] = 1_000_000_000                                   # on remplace les k premières valeurs par 1 milliard
    lignes.append({"nb_outliers": k, "moyenne": x.mean(), "médiane": np.median(x)})
print(pd.DataFrame(lignes).round(0))
# La moyenne est immédiatement tirée vers le haut dès 1 outlier. La médiane ne change presque pas
# tant que moins de la moitié des données est corrompue : on dit que son point de rupture est de 50 %.
```

</details>

**Ce que vous devez constater** : avec 100 valeurs corrompues sur 10 000 (soit 1 %), la moyenne atteint **10 millions** d'euros, alors que la médiane reste à environ **27 000 €**.

# Module 3 : Outliers dans une série de VL

## Avant de coder : l'erreur de saisie dans une série temporelle

Une VL mal saisie (par exemple **multipliée ou divisée par 10**) a une signature caractéristique : un **rendement énorme le jour de l'erreur**, suivi d'un **rendement opposé le lendemain**, quand la VL redevient normale. Exemple : la VL passe de 100 à 1 000 (+900 %), puis revient à 101 (-90 %).

**Il faut la distinguer d'un vrai krach** : après une vraie chute de marché, la VL **ne se « corrige » pas le lendemain**. Ce **test d'aller-retour** est notre critère principal pour séparer erreur et événement réel.

**Simulation.** On génère trois ans de VL, puis on introduit trois erreurs : une VL × 10, une VL ÷ 10 et une VL × 1,5. On garde une copie « vraie » (`vl_vraie`) pour vérifier nos corrections.

```python
# VL simulée sur 2024-2026 avec 3 erreurs de saisie
dates = pd.bdate_range("2024-01-01", "2026-11-30")         # jours ouvrés
r = rng.normal(0.0004, 0.009, len(dates))                  # rendements quotidiens : moyenne +0,04 %, écart-type 0,9 %
vl = pd.Series(100 * np.cumprod(1 + r), index=dates, name="VL")   # VL en base 100 (cumul des rendements)
vl_vraie = vl.copy()                                       # copie de référence, avant les erreurs

vl.iloc[150] = vl.iloc[150] * 10                           # VL du 151e jour multipliée par 10 (erreur de saisie)
vl.iloc[400] = vl.iloc[400] / 10                           # VL du 401e jour divisée par 10
vl.iloc[600] = vl.iloc[600] * 1.5                          # VL du 601e jour gonflée de 50 %
erreurs_reelles = vl.index[[150, 400, 600]]                # les dates des trois erreurs
print(erreurs_reelles.date)
```

### Exercice 3.1 : impact sur le risque

**Avant de coder.** On compare la **volatilité annualisée** et le **maximum drawdown** (voir atelier 3) calculés sur la VL erronée et sur la VL vraie, avec une petite fonction. `plot(logy=True)` utilise une échelle **logarithmique** pour voir à la fois les valeurs normales (autour de 100) et l'erreur (autour de 1 000).

1. Tracez la VL (échelle logarithmique) et repérez les erreurs.
2. Calculez volatilité annualisée et maximum drawdown avec la VL erronée puis avec la VL vraie.

<details><summary>Correction</summary>

```python
vl.plot(logy=True, title="VL avec erreurs de saisie")      # courbe avec échelle logarithmique sur l'axe vertical
plt.show()                                                 # affiche

def stats_risque(serie):
    ret = serie.pct_change().dropna()                      # rendements quotidiens
    vol = ret.std() * np.sqrt(252)                         # volatilité annualisée (écart-type x racine de 252)
    mdd = (serie / serie.cummax() - 1).min()               # maximum drawdown : pire chute depuis un sommet
    return pd.Series({"volatilité": vol, "max_drawdown": mdd})

print(pd.DataFrame({"VL erronée": stats_risque(vl), "VL vraie": stats_risque(vl_vraie)}).round(4))
# Trois erreurs suffisent à multiplier la volatilité par plus de 50 et à porter le drawdown à près de -99 %.
```

</details>

**Ce que vous devez constater** : la volatilité annualisée passe de **14 %** (vraie) à **731 %** (erronée), et le maximum drawdown de -14 % à -99 %. Un risk manager qui utiliserait cette série annoncerait un fonds absurdement risqué.

### Exercice 3.2 : détecter par le rendement

**Avant de coder.** On calcule les rendements puis un **score robuste** pour chacun : `(rendement - médiane) / MAD`. Un rendement dont le score dépasse **6** en valeur absolue est très atypique (seuil volontairement strict pour ne garder que les cas flagrants).

1. Calculez les rendements quotidiens.
2. Repérez avec un score robuste MAD (seuil 6) les rendements anormaux.
3. Quels jours sont signalés ? Retrouve-t-on les 3 erreurs ?

<details><summary>Correction</summary>

```python
ret = vl.pct_change().dropna()                             # rendements quotidiens
mad = stats.median_abs_deviation(ret, scale="normal")      # MAD des rendements (comparable à un écart-type, mais robuste)
z = (ret - ret.median()) / mad                             # score robuste : nombre de MAD entre chaque rendement et la médiane
suspects = ret[z.abs() > 6]                                # on garde les rendements au score supérieur à 6 en valeur absolue
print(suspects.round(4))
# Une erreur ponctuelle apparaît sur 2 jours consécutifs : le jour de l'erreur et le lendemain (retour à la normale).
```

</details>

**Ce que vous devez constater** : 6 rendements sont signalés, soit 3 paires de jours consécutifs : +894 % puis -90 % (VL × 10), -90 % puis +891 % (VL ÷ 10), +52 % puis -34 % (VL × 1,5). Chaque erreur apparaît **deux fois**.

### Exercice 3.3 : distinguer erreur et événement réel

**Avant de coder.** Le **test d'aller-retour** : pour un jour t, on multiplie `(1 + rendement du jour t)` par `(1 + rendement du jour t+1)`. Si le résultat est proche de 1 (à 5 % près), cela signifie que le lendemain **annule exactement** le mouvement : la VL est revenue à son niveau d'avant, donc la VL du jour t est probablement fausse. `ret.shift(-1)` récupère le rendement du lendemain.

Écrivez ce test et appliquez-le aux jours suspects.

<details><summary>Correction</summary>

```python
r_suiv = ret.shift(-1)                                     # rendement du lendemain, aligné sur chaque jour
aller_retour = ((1 + ret) * (1 + r_suiv) - 1).abs() < 0.05 # vrai si le lendemain annule le mouvement (5 % ≈ 3 écarts-types d'un mouvement sur 2 jours)

jours_erreur = ret.index[(z.abs() > 6) & aller_retour]     # jours à la fois atypiques ET annulés le lendemain
print("Jours détectés :", jours_erreur.date)
print("Erreurs réelles :", erreurs_reelles.date)
# Un vrai krach n'est pas annulé le lendemain : il serait signalé par le score robuste
# mais pas par le test d'aller-retour. On le conserve et on le fait valider par un humain.
```

</details>

**Ce que vous devez constater** : les 3 jours détectés sont **exactement les 3 dates d'erreur**. Le lendemain d'une erreur n'est pas retenu, car lui-même n'est pas annulé le jour d'après.

### Exercice 3.4 : filtre de Hampel et correction

**Avant de coder.** Le **filtre de Hampel** est une méthode automatique de détection dans une série. Pour chaque jour, on regarde la **fenêtre des 11 jours qui l'entourent** (5 avant, 5 après) : on calcule leur **médiane** et leur **MAD**. Si la VL du jour s'écarte de la médiane de plus de **6 MAD**, elle est suspecte. On **efface** alors les VL suspectes (`mask`) et on les **remplace par interpolation** (`interpolate`), c'est-à-dire par une ligne droite entre la VL d'avant et celle d'après.

1. Implémentez un filtre de Hampel (fenêtre de 11 jours centrée, seuil 6).
2. Remplacez les VL détectées par interpolation.
3. Comparez volatilité et drawdown avant et après correction.

<details><summary>Correction</summary>

```python
fenetre = 11                                                                  # fenêtre de 11 jours, centrée sur chaque date
med = vl.rolling(fenetre, center=True, min_periods=1).median()                # médiane locale (centrée) de la VL
mad = (vl - med).abs().rolling(fenetre, center=True, min_periods=1).median() * 1.4826   # MAD locale, mise à l'échelle d'un écart-type
hampel = (vl - med).abs() > 6 * mad                                           # vrai si la VL s'écarte de plus de 6 MAD de la médiane locale
print("VL suspectes :", vl.index[hampel].date)

vl_corrigee = vl.mask(hampel).interpolate()                # mask : remplace les VL suspectes par NaN ; interpolate : trace une droite pour combler
print(pd.DataFrame({"erronée": stats_risque(vl),
                    "corrigée": stats_risque(vl_corrigee),
                    "vraie": stats_risque(vl_vraie)}).round(4))
# Le filtre repère les 3 erreurs mais signale aussi une vingtaine de VL légitimes (faux positifs) :
# le seuil se règle sur l'historique,
# et toute correction doit être tracée (date, ancienne valeur, nouvelle valeur).
```

</details>

**Ce que vous devez constater** : le filtre signale **20 dates**, dont les 3 erreurs, donc environ 17 faux positifs. Malgré cela, après correction la volatilité (13,8 %) et le drawdown (-14 %) sont **très proches des valeurs vraies** (14,2 % et -14 %). **Règle de traçabilité** : toute correction doit être journalisée (date, ancienne valeur, nouvelle valeur) et validée.

# Module 4 : Outliers dans un univers de fonds

## Avant de coder

**Les erreurs typiques d'une base de fonds** : unités mélangées (k€, M€, Md€), décimale mal placée (1,5 % saisi 15 %), valeurs négatives impossibles.

**Deux précautions pour bien détecter :**

1. **Passer au logarithme pour les variables très asymétriques.** L'encours des fonds s'étale sur plusieurs ordres de grandeur (de 50 M€ à plusieurs Md€). Le **logarithme** ramène ces écarts à une échelle comparable (multiplier l'encours par 10 ajoute toujours la même quantité au logarithme) : on détecte alors les valeurs aberrantes sur une échelle « plate ».
2. **Détecter au sein de chaque classe d'actifs.** Une performance de +30 % est banale pour des actions mais aberrante pour des obligations. On compare donc chaque fonds à **ses pairs**.

**`groupby(...).transform(...)`** applique une fonction **par groupe** et renvoie un résultat de **même taille que le tableau d'origine** : on obtient une colonne qui indique, pour chaque fonds, s'il est atypique **dans sa classe**.

**Règles métier** : des contraintes indiscutables (un encours positif, des frais inférieurs à 5 %), qui complètent les statistiques. Une valeur qui viole une règle métier est une **erreur** ; une valeur seulement atypique statistiquement est à **vérifier**.

```python
n = 60                                                                           # 60 fonds
classes = rng.choice(["Actions", "Obligations", "Diversifié"], n)                # une classe d'actifs tirée au hasard pour chaque fonds
fonds = pd.DataFrame({
    "nom_fonds": [f"Fonds {i+1:02d}" for i in range(n)],                         # noms : Fonds 01, Fonds 02...
    "classe_actifs": classes,
    "encours_meur": np.round(rng.lognormal(6.5, 0.8, n), 1),                     # encours en M EUR (loi log-normale : asymétrique), médiane environ 665
    "frais_pct": np.round(np.clip(rng.normal(1.0, 0.35, n), 0.1, None), 2),      # frais en % (au moins 0,1 %)
    "perf_1a_pct": np.round(rng.normal(5, 4, n), 2),                             # performance à 1 an en %
})
# Erreurs injectées
fonds.loc[7, "encours_meur"] = 5_000_000      # unité erronée (k EUR au lieu de M EUR)
fonds.loc[21, "encours_meur"] = -200          # encours négatif
fonds.loc[33, "frais_pct"] = 15.0             # 1,5 % saisi 15 %
fonds.loc[45, "perf_1a_pct"] = 85.0           # performance suspecte (à valider avec le métier)
```

### Exercice 4.1 : visualiser

**Avant de coder.** Une **boîte à moustaches** (`boxplot`) montre la médiane (trait central), la boîte (de Q1 à Q3), les moustaches (la zone « normale ») et les **points isolés** (valeurs suspectes). On le fait par classe d'actifs, en échelle logarithmique. L'échelle logarithmique est impossible pour des valeurs négatives ou nulles : on les écarte pour le tracé.

Tracez un diagramme en boîtes de `encours_meur` par classe d'actifs en échelle logarithmique. Les points isolés sont-ils cohérents avec les erreurs injectées ?

<details><summary>Correction</summary>

```python
positifs = fonds[fonds["encours_meur"] > 0]                           # on retire l'encours négatif (le log n'existe pas pour une valeur <= 0)
positifs.boxplot(column="encours_meur", by="classe_actifs")           # une boîte par classe d'actifs
plt.yscale("log")                                                     # échelle logarithmique sur l'axe vertical
plt.suptitle("")                                                      # supprime le titre automatique de pandas
plt.title("Encours par classe d'actifs (échelle log, valeurs positives)")   # titre
plt.show()                                                            # affiche
# L'encours de 5 000 000 apparaît loin au-dessus des boîtes. L'encours négatif ne peut pas
# être affiché en log : il se détecte par une règle métier (encours <= 0).
```

</details>

### Exercice 4.2 : IQR par classe d'actifs

**Avant de coder.** On définit `flag_iqr(s, k)` : vrai pour une valeur située hors de [Q1 - k × IQR ; Q3 + k × IQR]. On l'applique **par classe d'actifs** avec `groupby(...).transform(...)` aux colonnes `frais_pct`, `perf_1a_pct` et au **logarithme de l'encours** (`np.log`). `.where(condition)` met `NaN` là où la condition est fausse : on neutralise ainsi les encours négatifs avant le logarithme. On obtient trois colonnes `out_...` de vrai/faux.

Affichez les fonds signalés.

<details><summary>Correction</summary>

```python
def flag_iqr(s, k=1.5):
    """Vrai pour les valeurs hors de [Q1 - k*IQR ; Q3 + k*IQR]."""
    q1, q3 = s.quantile([0.25, 0.75])                    # premier et troisième quartiles
    iqr = q3 - q1                                        # écart interquartile
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)       # vrai en dehors des moustaches

fonds["log_encours"] = np.log(fonds["encours_meur"].where(fonds["encours_meur"] > 0))   # logarithme de l'encours ; NaN si l'encours est <= 0
for col in ["frais_pct", "perf_1a_pct", "log_encours"]:                                 # on traite les trois colonnes
    fonds["out_" + col] = fonds.groupby("classe_actifs")[col].transform(flag_iqr)       # détection au sein de chaque classe d'actifs

cols_out = [c for c in fonds.columns if c.startswith("out_")]                           # liste des colonnes de drapeaux
print(fonds.loc[fonds[cols_out].any(axis=1),                                            # lignes où au moins un drapeau est levé
                ["nom_fonds", "classe_actifs", "encours_meur", "frais_pct", "perf_1a_pct"] + cols_out])
# La comparaison se fait au sein de chaque classe : 85 % de performance est suspect pour des obligations,
# moins pour des actions. Quelques fonds légitimes peuvent aussi être signalés (faux positifs).
```

</details>

**Ce que vous devez constater** : 15 fonds sont signalés. Les erreurs injectées (encours de 5 000 000, frais de 15 %, performance de 85 %) y figurent, mais aussi plusieurs fonds légitimes (faux positifs inévitables avec l'IQR sur de petits groupes). C'est pourquoi on distingue « Erreur » et « À vérifier » à l'exercice suivant.

### Exercice 4.3 : règles métier et décision

**Avant de coder.** `np.select([condition1, condition2], [résultat1, résultat2], default=...)` applique les conditions **dans l'ordre** : pour chaque ligne, le premier cas vrai l'emporte. On l'utilise pour créer la colonne `statut`.

1. Ajoutez les règles métier : `encours_meur <= 0`, `frais_pct > 5`, `abs(perf_1a_pct) > 50`.
2. Créez `statut` : « Erreur » (règle métier violée), « À vérifier » (outlier statistique seul), « OK ».
3. Dénombrez les statuts.

<details><summary>Correction</summary>

```python
regle_metier = ((fonds["encours_meur"] <= 0)               # encours négatif ou nul
                | (fonds["frais_pct"] > 5)                 # frais supérieurs à 5 %
                | (fonds["perf_1a_pct"].abs() > 50))       # performance de plus de 50 % en valeur absolue
stat = fonds[cols_out].any(axis=1)                         # vrai si au moins un test statistique est déclenché

fonds["statut"] = np.select([regle_metier, stat], ["Erreur", "À vérifier"], default="OK")   # 1er cas vrai l'emporte
print(fonds["statut"].value_counts())                      # nombre de fonds par statut
print(fonds[fonds["statut"] == "Erreur"][["nom_fonds", "encours_meur", "frais_pct", "perf_1a_pct"]])
# np.select applique les conditions dans l'ordre : "Erreur" prime sur "À vérifier".
# Le statut "Erreur" désigne une donnée à corriger à la source ; "À vérifier" nécessite un avis humain.
# Remarque : l'encours de 5 000 000 M EUR (5 000 Md EUR) n'est pas attrapé par ces règles métier,
# seul le test statistique le signale. Ajoutez une borne haute si besoin.
```

</details>

**Ce que vous devez constater** : 44 fonds « OK », 13 « À vérifier » et 3 « Erreur » (encours négatif, frais de 15 %, performance de 85 %). L'encours de 5 000 Md€ n'est pas dans les « Erreurs » : il est seulement « À vérifier », car aucune règle métier ne fixe de **borne haute** : à ajouter.

# Module 5 : Mini-projet, rapport de qualité de données

## Avant de coder

**Contexte.** Avant chaque comité, l'équipe doit **contrôler automatiquement** les données de l'univers de fonds. Une fonction réutilisable et un rapport exportable permettent de refaire le contrôle chaque mois sans repartir de zéro.

**Principe de la fonction `controle_qualite`** :
1. pour chaque colonne à contrôler et pour chaque classe d'actifs ;
2. on calcule la **médiane** et la **MAD** du groupe ;
3. on calcule le **score robuste** de chaque valeur ;
4. on liste celles dont le score dépasse le seuil (3,5 par défaut), avec : l'index du fonds, son nom, la colonne, la valeur, le score et la classe d'actifs.

**Livrables** : la fonction, le rapport en CSV, un graphique du nombre d'anomalies par colonne et 3 lignes de commentaire.

**Grille** : fonction réutilisable /6, détection par groupe /4, export /2, graphique /3, commentaire /3, lisibilité /2.

### Mini-projet

Écrivez `controle_qualite`, appliquez-la à `fonds` pour `frais_pct`, `perf_1a_pct` et `log_encours`, exportez `rapport_qualite.csv` et tracez le graphique.

<details><summary>Correction</summary>

```python
def controle_qualite(df, colonnes, seuil=3.5, groupe="classe_actifs"):
    """Renvoie les anomalies par score robuste MAD, calculé au sein de chaque groupe."""
    lignes = []                                                       # liste des anomalies trouvées
    for col in colonnes:                                              # pour chaque colonne à contrôler
        for nom_groupe, sous in df.groupby(groupe):                   # pour chaque classe d'actifs
            s = sous[col].dropna()                                    # valeurs du groupe, sans les valeurs manquantes
            mad = stats.median_abs_deviation(s, scale="normal")       # MAD du groupe
            if mad == 0:                                              # groupe sans dispersion : rien à signaler
                continue
            score = (s - s.median()) / mad                            # score robuste de chaque valeur du groupe
            for idx in score.index[score.abs() > seuil]:              # pour chaque valeur au-dessus du seuil
                lignes.append({"index": idx, "nom_fonds": df.loc[idx, "nom_fonds"],
                               groupe: nom_groupe, "colonne": col,
                               "valeur": df.loc[idx, col], "score_robuste": round(score[idx], 2)})
    return pd.DataFrame(lignes)                                       # tableau des anomalies

rapport = controle_qualite(fonds, ["frais_pct", "perf_1a_pct", "log_encours"])     # on lance le contrôle
rapport.to_csv("rapport_qualite.csv", index=False)                    # export CSV (index=False : sans la colonne de numéros de ligne)
print(rapport)

rapport["colonne"].value_counts().plot(kind="bar", title="Anomalies détectées par colonne")   # barres : nombre d'anomalies par colonne
plt.ylabel("Nombre d'anomalies")                                      # axe vertical
plt.tight_layout()                                                    # marges
plt.show()                                                            # affiche
# Commentaire : le score robuste par classe d'actifs repère les erreurs d'unité et de décimale
# sans être masqué par elles. Les cas signalés sont à valider avec le métier avant correction.
# La liste complète est conservée dans rapport_qualite.csv pour la traçabilité.
```

</details>

**Ce que vous devez constater** : le rapport contient 8 anomalies, dont les 3 erreurs injectées avec des scores très élevés (frais de 15 % : score 68 ; performance de 85 % : score 17 ; encours erroné : score 11). Les autres lignes, avec des scores proches du seuil (3,6 à 4), sont des cas limites à examiner.

# Module 6 : QCM de validation

1. Qu'est-ce qu'un outlier ? a) une valeur manquante b) une valeur très éloignée des autres c) la moyenne d) un doublon
2. Pourquoi la médiane est-elle plus robuste que la moyenne ? a) elle est plus rapide à calculer b) elle dépend de l'ordre des valeurs et non de leur amplitude c) elle ignore les doublons d) elle suppose une loi normale
3. Quelle limite a la règle « médiane ± 2σ » avec un outlier géant ? a) σ est gonflé par l'outlier, ce qui masque les autres anomalies b) elle supprime trop peu de valeurs normales c) elle ne fonctionne qu'avec des entiers d) aucune
4. Un outlier selon l'IQR est hors de : a) [Q1 − IQR ; Q3 + IQR] b) [Q1 − 1,5·IQR ; Q3 + 1,5·IQR] c) [min ; max] d) [médiane ± σ]
5. Le MAD normalisé (`scale="normal"`) est comparable à : a) la variance b) un écart-type pour une loi normale c) le mode d) l'IQR
6. Une VL multipliée par 10 par erreur donne : a) un rendement de +900 % suivi de −90 % b) un rendement de +10 % c) un rendement nul d) un rendement négatif le jour même
7. Distinguer une erreur d'un krach réel repose notamment sur : a) le signe du rendement b) le retour à la normale le lendemain (aller-retour) c) la taille de l'échantillon d) la classe d'actifs
8. Winsoriser consiste à : a) supprimer les extrêmes b) ramener les extrêmes aux percentiles choisis c) remplacer par la moyenne d) trier la série
9. Pourquoi détecter par classe d'actifs ? a) pour accélérer le code b) car une valeur normale pour une classe peut être aberrante pour une autre c) car pandas l'impose d) pour supprimer les doublons
10. Un faux positif est : a) une anomalie non détectée b) une valeur normale signalée à tort comme anormale c) une erreur de saisie d) un outlier supprimé

<details><summary>Correction</summary>

**Corrigé** : 1-b, 2-b, 3-a, 4-b, 5-b, 6-a, 7-b, 8-b, 9-b, 10-b.

</details>

## Bonnes pratiques

- **Visualiser avant de supprimer** : histogramme, boîte à moustaches, échelle logarithmique.
- Utiliser des **statistiques robustes** (médiane, MAD, IQR) plutôt que moyenne et écart-type pour détecter.
- **Transformer les variables asymétriques** (logarithme) avant de détecter.
- **Combiner règles métier et tests statistiques**.
- **Ne jamais supprimer silencieusement** : tracer ce qui est détecté, corrigé et pourquoi.
- **Un outlier n'est pas toujours une erreur** : un vrai événement de marché doit être conservé.

## Extensions possibles

- `IsolationForest` et `LocalOutlierFactor` (scikit-learn) pour des anomalies multivariées.
- Détection d'anomalies sur des flux de collecte et sur des écarts de suivi.
- Contrôles de qualité automatisés dans un pipeline de données (tests, alertes).
- Estimation robuste de la volatilité (EWMA, estimateurs robustes).
