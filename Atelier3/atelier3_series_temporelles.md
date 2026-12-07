# Atelier 3 : Séries temporelles de valeurs liquidatives en gestion d'actifs (version expliquée et commentée)

**Public** : participants gérants d'actifs, analystes, risk managers (niveau débutant à intermédiaire en Python)
**Durée** : 1 journée (environ 6 h 30)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : Atelier 1 (pandas, matplotlib) et Atelier 2 (moyenne, écart-type, lois de probabilité, VaR)

**Contexte fil rouge** : vous suivez trois fonds d'un gérant d'actifs européen (actions, diversifié, monétaire) face à un indice de référence. À partir de leurs **valeurs liquidatives (VL)** quotidiennes, vous calculez rendements, volatilité, drawdown, VaR et indicateurs relatifs à l'indice, puis vous produisez une **fiche risque/performance**.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les conventions de calcul (252 jours de bourse par an, taux sans risque de 2 %) sont pédagogiques.

## Comment lire cet atelier

- **Avant chaque code** : un encadré « Avant de coder » explique la notion avec des mots simples et un exemple de gestion d'actifs.
- **Dans chaque code** : chaque ligne importante est commentée (le texte après `#` dit ce que fait la ligne).
- **Après chaque code** : une rubrique « Ce que vous devez constater » donne la lecture du résultat.

## Objectifs pédagogiques

1. Charger une série temporelle avec un index de dates (`parse_dates`, `index_col`) et la nettoyer (valeurs manquantes, `ffill`).
2. Sélectionner des périodes par date (`loc['2025-03':'2025-06']`).
3. Calculer rendements simples et logarithmiques (`pct_change`, `np.log`) et performance cumulée.
4. Utiliser des fenêtres glissantes (`rolling`) : volatilité, moyennes mobiles, corrélation.
5. Rééchantillonner (`resample`) en mensuel et calculer la performance par année civile.
6. Mesurer le risque : drawdown, VaR historique, asymétrie et kurtosis.
7. Comparer à un indice : bêta, tracking error, ratio d'information.
8. Produire une fiche risque/performance exportable.

## Glossaire : les mots à connaître

| Mot | Signification simple | Exemple |
|---|---|---|
| **VL** (valeur liquidative) | le **prix d'une part** d'un fonds, calculé chaque jour ouvré | une VL de 105,30 € |
| **Série temporelle** | une suite de valeurs **ordonnées dans le temps** | la VL d'un fonds jour après jour |
| **Base 100** | on ramène la première valeur à 100 pour comparer plusieurs fonds sur une même échelle | une VL à 112 signifie +12 % depuis le départ |
| **Rendement** | la variation relative d'une VL d'un jour à l'autre | de 100 à 101 : rendement de +1 % |
| **Performance cumulée** | le gain (ou la perte) total depuis l'origine | +25 % sur 3 ans |
| **Volatilité** | l'**écart-type des rendements** : mesure à quel point la VL varie ; plus elle est élevée, plus le fonds est risqué | 15 % par an |
| **Drawdown** | la baisse depuis le **dernier plus haut** de la VL | -20 % par rapport au sommet |
| **VaR** (Value at Risk) | la perte qu'on ne dépasse pas dans 95 % des cas | VaR à 95 % de -1,9 % par jour |
| **Corrélation** | la tendance de deux séries à évoluer ensemble : de -1 (sens opposés) à +1 (même sens) | 0,98 entre un fonds actions et son indice |
| **Bêta** | la **sensibilité** d'un fonds à son indice | bêta de 1,05 : si l'indice gagne 1 %, le fonds gagne environ 1,05 % |
| **Tracking error** | l'écart-type de la différence de rendement entre le fonds et son indice : mesure à quel point le fonds s'écarte de son indice | 3,6 % par an |
| **Ratio d'information** | le surplus de rendement par rapport à l'indice, rapporté à la tracking error | mesure l'efficacité d'un gérant actif |
| **Ratio de Sharpe** | le rendement au-delà du taux sans risque, rapporté à la volatilité : rendement obtenu par unité de risque | 0,7 |

## Fil rouge avec les ateliers précédents

| Atelier | Notion | Reprise en séries temporelles |
|---|---|---|
| 1 | `read_csv`, `groupby`, `merge`, `datetime` | index de dates, `resample` |
| 1 | `apply`, `lambda` | rendement cumulé sur une période |
| 2 | moyenne, **écart-type**, loi normale, VaR à 95 % | volatilité, VaR historique contre VaR normale |
| 2 | simulation (Monte-Carlo) | génération des VL simulées |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et génération des VL | 25 min |
| 1 | Index de dates, nettoyage, sélection par période | 55 min |
| 2 | Rendements et performance cumulée | 55 min |
| 3 | Fenêtres glissantes | 65 min |
| 4 | Rééchantillonnage et performance calendaire | 45 min |
| 5 | Risque : drawdown et VaR | 65 min |
| 6 | Comparaison à l'indice | 55 min |
| 7 | Mini-projet : fiche risque/performance | 40 min |
| 8 | QCM et bilan | 20 min |

# Module 0 : Mise en place

## Avant de coder

**Que va-t-on fabriquer ?** Un jeu de VL quotidiennes de quatre séries : l'**indice de référence** et trois fonds (actions, diversifié, monétaire). Comme nous n'utilisons pas de vraies données, nous les **simulons** :

1. On tire les **rendements quotidiens** de l'indice au hasard (légèrement positifs en moyenne, avec une dispersion d'environ 1,1 % par jour).
2. On injecte **40 jours de marché dégradé** (rendements plus bas) pour avoir une période de stress à étudier.
3. Chaque fonds **suit l'indice avec un coefficient** (le **bêta**) plus un petit bruit qui lui est propre :
   - fonds actions : bêta de 1,05 (il suit l'indice de près) ;
   - fonds diversifié : bêta de 0,50 (moitié moins sensible) ;
   - fonds monétaire : pas de lien avec l'indice, un rendement minuscule et presque constant.
4. On transforme les rendements en **VL** : on part de 100 et on applique chaque jour le rendement du jour (c'est le rôle de `np.cumprod`, qui multiplie les facteurs `1 + rendement` les uns après les autres).
5. On **retire volontairement 3 VL** pour s'entraîner au nettoyage de données.

`pd.bdate_range` fabrique la liste des **jours ouvrés** (du lundi au vendredi), car les VL ne sont pas publiées le week-end.

```python
import numpy as np                   # NumPy : calcul numérique et tirages aléatoires
import pandas as pd                  # pandas : tableaux de données et séries temporelles
import matplotlib.pyplot as plt      # matplotlib : graphiques
from scipy import stats              # SciPy : lois de probabilité (utile pour la VaR avec la loi normale)

rng = np.random.default_rng(42)      # graine : mêmes nombres aléatoires pour tous les participants
```

```python
# --- 1) Les dates : tous les jours ouvrés du 02/01/2023 au 30/11/2026
dates = pd.bdate_range("2023-01-02", "2026-11-30")     # liste des jours ouvrés entre deux dates
T = len(dates)                                         # nombre de jours (environ 1 000)

# --- 2) Les rendements quotidiens de l'indice de référence
r_idx = rng.normal(0.0003, 0.011, T)                   # tirages en cloche : moyenne +0,03 % par jour, écart-type 1,1 % par jour
r_idx[300:340] += rng.normal(-0.004, 0.010, 40)        # sur 40 jours consécutifs (du jour 300 au jour 339), on ajoute un choc négatif : le stress

# --- 3) Les rendements des fonds : sensibilité (bêta) à l'indice + un bruit propre au fonds
r_act = 1.05 * r_idx + rng.normal(0.0001, 0.002, T)    # fonds actions : bêta de 1,05
r_div = 0.50 * r_idx + rng.normal(0.00005, 0.0015, T)  # fonds diversifié : bêta de 0,50
r_mon = 0.00008 + rng.normal(0, 0.00003, T)            # fonds monétaire : rendement quasi constant, presque sans risque

# --- 4) Des rendements aux VL en base 100
vl = pd.DataFrame({                                    # on assemble 4 colonnes dans un tableau
    "indice_europe":    100 * np.cumprod(1 + r_idx),   # np.cumprod : multiplie les (1 + rendement) jour après jour ; on part de 100
    "fonds_actions":    100 * np.cumprod(1 + r_act),
    "fonds_diversifie": 100 * np.cumprod(1 + r_div),
    "fonds_monetaire":  100 * np.cumprod(1 + r_mon),
}, index=dates).round(4)                               # index = les dates ; round(4) : 4 décimales, comme une vraie VL
vl.index.name = "date"                                 # on nomme l'index pour qu'il s'appelle « date » dans le fichier

# --- 5) Trois VL « non publiées » (valeurs manquantes volontaires) dans la colonne n° 1 (fonds actions)
vl.iloc[[10, 200, 500], 1] = np.nan                    # iloc : sélection par position ; NaN = « Not a Number », une valeur manquante

vl.to_csv("vl.csv")                                    # sauvegarde dans un fichier, comme un export d'une base de VL
print(vl.shape)                                        # (nombre de lignes, nombre de colonnes)
```

**Ce que vous devez constater** : le tableau contient environ **1 021 lignes** (une par jour ouvré) et **4 colonnes**. Un fichier `vl.csv` a été créé : c'est lui que nous chargeons au module 1, comme on le ferait avec un export réel.

# Module 1 : Index de dates, nettoyage, sélection par période

## Avant de coder : trois idées clés

**1. L'index de dates.** Dans un tableau pandas, l'**index** est l'étiquette de chaque ligne. Pour une série temporelle, on met les **dates** en index (type `DatetimeIndex`). Cela débloque des fonctions très pratiques : sélectionner par période (`'2025'`, `'2025-03'`), regrouper par mois ou par année, calculer sur des fenêtres glissantes.

**2. Les valeurs manquantes.** Une VL peut manquer (non publiée, jour férié local, erreur). Pandas la note `NaN`. Si on ne la traite pas, les calculs de rendement sont faussés autour du trou. La solution classique : `ffill()` (*forward fill*) qui **reporte la dernière VL connue**. Justification : un jour sans publication, la valeur du fonds est considérée inchangée par rapport à la veille.

**3. La sélection par date.** Avec un index de dates, `vl.loc["2025-03":"2025-06"]` renvoie toutes les lignes de mars à juin 2025. **Attention** : avec des dates, la borne de fin est **incluse** (juin entier).

### Exercice 1.1 : chargement

**Avant de coder.** `pd.read_csv` charge un fichier. Deux options importantes :
- `index_col="date"` : la colonne `date` devient l'**index** du tableau ;
- `parse_dates=True` : pandas **convertit** l'index en vraies dates (sinon ce serait du texte).

1. Chargez `vl.csv` dans `vl` avec la colonne `date` en index de dates.
2. Affichez `head()`, `tail()`, `shape` et `info()`.
3. Comptez les valeurs manquantes par colonne.

<details><summary>Correction</summary>

```python
vl = pd.read_csv("vl.csv", index_col="date", parse_dates=True)   # charge le fichier ; la colonne date devient l'index, au format date
print(vl.head())                  # les 5 premières lignes : on vérifie que les dates et les VL sont bien lues
print(vl.tail())                  # les 5 dernières lignes : la fin de la période
print(vl.shape)                   # nombre de lignes et de colonnes
vl.info()                         # types de colonnes (float64 = nombres décimaux) et nombre de valeurs non nulles
print(vl.isna().sum())            # isna() : vrai là où il manque une valeur ; sum() les compte par colonne
```

</details>

**Ce que vous devez constater** : `info()` indique un index de type `DatetimeIndex`. La colonne `fonds_actions` a **3 valeurs manquantes**, les autres colonnes sont complètes.

### Exercice 1.2 : nettoyage

**Avant de coder.** On repère d'abord les dates concernées, puis on applique `ffill()`. Il existe une alternative, `interpolate()`, qui trace une droite entre la dernière et la prochaine VL connues : pour des VL quotidiennes, les deux donnent des résultats très proches.

1. Repérez les dates des VL manquantes.
2. Remplacez-les par la dernière VL connue (`ffill`).
3. Vérifiez qu'il n'en reste aucune.

<details><summary>Correction</summary>

```python
manquants = vl[vl["fonds_actions"].isna()]            # on garde les lignes où la VL du fonds actions est manquante
print(manquants.index.tolist())                       # les 3 dates concernées

vl = vl.ffill()                                       # remplace chaque NaN par la valeur de la ligne précédente
print(vl.isna().sum().sum())                          # premier sum() : par colonne ; second sum() : total général. Doit afficher 0
# Justification : une VL absente un jour ouvré est assimilée à la valeur de la veille.
# (alternative : interpolate() pour une interpolation linéaire)
```

</details>

### Exercice 1.3 : sélection par période

**Avant de coder.** `vl.loc["2025"]` sélectionne **toute l'année 2025**. `vl.loc["2025-03":"2025-06", ["fonds_actions", "indice_europe"]]` sélectionne les lignes de mars à juin **et** deux colonnes. Pour lire la première et la dernière VL de la période, on utilise `iloc[0]` et `iloc[-1]` (la position -1 désigne le dernier élément).

1. Extrayez toute l'année 2025.
2. Extrayez de mars à juin 2025 pour `fonds_actions` et `indice_europe`.
3. Quelles sont la VL de début et de fin de la période 2025 pour `fonds_actions` ?

<details><summary>Correction</summary>

```python
vl_2025 = vl.loc["2025"]                                                   # toutes les lignes de l'année 2025
periode = vl.loc["2025-03":"2025-06", ["fonds_actions", "indice_europe"]]  # de mars à juin 2025 (juin inclus), 2 colonnes
print(periode.head())                                                      # les premières lignes de cette période

debut = vl_2025["fonds_actions"].iloc[0]                                   # première VL de 2025
fin = vl_2025["fonds_actions"].iloc[-1]                                    # dernière VL de 2025
print(f"VL début 2025 : {debut:.2f} | VL fin 2025 : {fin:.2f} | variation : {fin / debut - 1:.1%}")

vl_2025[["fonds_actions", "indice_europe"]].plot(title="VL 2025 (base 100 à l'origine)")   # courbes des deux séries sur 2025
plt.show()                                                                 # affiche le graphique
```

</details>

# Module 2 : Rendements et performance cumulée

## Avant de coder

**Le rendement du jour.** Si la VL passe de 100 à 101, le rendement est de **+1 %**, soit 101 / 100 - 1. La fonction `pct_change()` fait ce calcul pour chaque jour par rapport au jour précédent. La première ligne n'a pas de « veille » : son rendement est vide (`NaN`), on la supprime avec `dropna()`.

**Rendement simple ou logarithmique ?**

| | Rendement simple | Rendement logarithmique |
|---|---|---|
| Idée | variation relative classique | variation exprimée en « taux continu » |
| Calcul pandas | `vl.pct_change()` | `np.log(vl / vl.shift(1))` |
| Propriété | on **multiplie** les facteurs `1 + r` pour enchaîner | on peut **additionner** les rendements dans le temps |
| Usage | présentation, performance | modèles statistiques |

Pour de petits rendements quotidiens (de l'ordre de 1 %), **les deux sont presque identiques**.

**La performance cumulée n'est pas la somme des rendements.** Les rendements se **composent** (on les multiplie). Exemple : -50 % puis +50 % ne ramène pas à zéro, mais à -25 % (100 → 50 → 75). La performance cumulée est donc le **produit** des `(1 + r)` moins 1 : en pandas, `(1 + ret).cumprod() - 1`.

```python
# Démonstration : les rendements se composent, ils ne s'additionnent pas
vl_depart = 100
apres_baisse = vl_depart * (1 - 0.50)           # -50 % : de 100 à 50
apres_hausse = apres_baisse * (1 + 0.50)        # puis +50 % : de 50 à 75
print("VL finale :", apres_hausse)              # 75, et non 100
print("Performance cumulée :", apres_hausse / vl_depart - 1)   # -25 %, alors que la somme des rendements vaut 0
```

### Exercice 2.1 : rendements quotidiens

1. Calculez les rendements simples (`ret`) avec `pct_change`, en supprimant la première ligne vide.
2. Calculez les rendements logarithmiques (`ret_log`).
3. Vérifiez que, pour de petits rendements, les deux sont proches.

<details><summary>Correction</summary>

```python
ret = vl.pct_change().dropna()                 # rendement simple de chaque jour ; dropna() retire la 1re ligne, vide
ret_log = np.log(vl / vl.shift(1)).dropna()    # shift(1) décale d'un jour : vl / vl.shift(1) = VL du jour / VL de la veille ; log = rendement logarithmique

print(ret.describe().round(4))                 # résumé statistique : nombre, moyenne, écart-type (volatilité quotidienne), min, quartiles, max
print("Écart absolu max :", (ret - ret_log).abs().max().round(5).to_dict())   # plus grand écart entre les deux méthodes, par série
```

</details>

**Ce que vous devez constater** : dans `describe()`, la ligne **`std`** est la **volatilité quotidienne** (l'écart-type des rendements) : environ 1,1 % pour l'indice et 1,2 % pour le fonds actions, contre 0,6 % pour le diversifié et presque 0 pour le monétaire. L'écart entre rendement simple et logarithmique est de l'ordre du millième : négligeable.

### Exercice 2.2 : performance cumulée

**Avant de coder.** `(1 + ret).cumprod()` multiplie les facteurs `1 + rendement` jour après jour : on obtient la VL en base 1. En retirant 1, on a la performance cumulée depuis l'origine.

1. Calculez la performance cumulée de chaque série depuis l'origine.
2. Tracez les 4 courbes.
3. Quel fonds a le mieux performé sur la période ?

<details><summary>Correction</summary>

```python
perf = (1 + ret).cumprod() - 1                 # (1+r1) x (1+r2) x ... - 1 : gain ou perte total depuis le départ
perf.plot(title="Performance cumulée depuis le 02/01/2023")   # une courbe par colonne
plt.ylabel("Performance")                      # nom de l'axe vertical (0,1 = +10 %)
plt.show()                                     # affiche
print((perf.iloc[-1] * 100).round(2))          # dernière ligne = performance totale, convertie en %
print("Meilleure performance :", perf.iloc[-1].idxmax())   # idxmax : nom de la colonne qui a la valeur la plus haute
```

</details>

**Ce que vous devez constater** : sur la période simulée, le **monétaire** gagne environ +8,5 %, le diversifié +0,9 %, tandis que l'indice (-22 %) et le fonds actions (-29 %) perdent à cause de la période de stress. Le fonds actions **amplifie** la baisse de l'indice (bêta de 1,05).

### Exercice 2.3 : jours extrêmes

**Avant de coder.** On cherche les jours « spéciaux » d'un fonds : le meilleur, le pire, et le nombre de jours de baisse de plus de 2 %. `idxmax()` / `idxmin()` renvoient la **date** du maximum / minimum. Astuce : une condition comme `s < -0.02` donne des vrai/faux ; `.sum()` les additionne (vrai = 1), ce qui **compte** les jours concernés.

Identifiez, pour `fonds_actions`, le meilleur jour, le pire jour et le nombre de jours à plus de -2 % de baisse.

<details><summary>Correction</summary>

```python
s = ret["fonds_actions"]                                      # rendements quotidiens du fonds actions
print("Meilleur jour :", s.idxmax().date(), round(s.max(), 4))   # date et valeur du meilleur rendement
print("Pire jour     :", s.idxmin().date(), round(s.min(), 4))   # date et valeur du pire rendement
print("Jours < -2 %  :", int((s < -0.02).sum()))               # nombre de jours où le rendement est inférieur à -2 %
```

</details>

# Module 3 : Fenêtres glissantes

## Avant de coder

**L'idée.** Une statistique calculée sur **toute** la période (une volatilité unique) cache l'évolution : le risque d'un fonds change avec le temps. Une **fenêtre glissante** (`rolling`) calcule la statistique sur **les n derniers jours**, et la fait glisser jour après jour. On obtient une **courbe** de la statistique.

Petit exemple pour voir le mécanisme :

```python
petite_serie = pd.Series([1, 2, 3, 4, 5, 6])                  # six valeurs
print(petite_serie.rolling(3).mean().tolist())                # moyenne des 3 dernières valeurs, pas à pas
# Résultat : [nan, nan, 2.0, 3.0, 4.0, 5.0]
# Les deux premières valeurs sont vides (il faut 3 valeurs pour commencer). Ensuite : (1+2+3)/3 = 2, (2+3+4)/3 = 3, etc.
```

## Rappel : la volatilité et son annualisation

Comme vu à l'atelier 2, la **volatilité est l'écart-type des rendements**. Calculée sur des rendements **quotidiens**, elle est une volatilité quotidienne. Pour la comparer aux volatilités affichées dans les documents (qui sont annuelles), on l'**annualise** en la multipliant par **√252** (≈ 15,9), car une année compte environ 252 jours de bourse.

**Pourquoi la racine carrée et non 252 ?** Les variations d'un jour à l'autre sont (à peu près) indépendantes : elles ne s'additionnent pas en ligne droite, elles se compensent en partie. L'incertitude sur un an croît donc comme la **racine du nombre de jours**. Exemple : une volatilité quotidienne de 1 % donne 1 % × 15,9 ≈ **15,9 % par an**.

## Les moyennes mobiles et leurs croisements

Une **moyenne mobile** lisse la courbe en moyennant les n derniers jours. En comparant une moyenne **courte** (50 jours) à une moyenne **longue** (200 jours), on lit la tendance : quand la courte passe **au-dessus** de la longue, la tendance récente est haussière ; quand elle passe **en dessous**, baissière. Chaque changement de position est un **croisement**, souvent utilisé comme signal en analyse technique.

### Exercice 3.1 : volatilité glissante

1. Calculez la volatilité annualisée sur 21 jours (≈ 1 mois de bourse) pour chaque série.
2. Tracez-la pour `fonds_actions` et `fonds_diversifie`.
3. À quelle période la volatilité de `fonds_actions` est-elle la plus élevée ?

<details><summary>Correction</summary>

```python
vol21 = ret.rolling(21).std() * np.sqrt(252)     # écart-type des 21 derniers rendements, multiplié par racine de 252 pour l'annualiser
vol21[["fonds_actions", "fonds_diversifie"]].plot(title="Volatilité annualisée glissante (21 jours)")   # 2 courbes
plt.ylabel("Volatilité annualisée (0,2 = 20 %)")                  # axe vertical
plt.show()                                                        # affiche
print("Pic de volatilité :", vol21["fonds_actions"].idxmax().date(),      # date du maximum de la courbe
      round(vol21["fonds_actions"].max(), 3))                             # valeur du maximum
# Le pic (mars 2024) correspond à la période de stress injectée dans la simulation.
```

</details>

**Ce que vous devez constater** : la volatilité du fonds actions oscille autour de 18 % et **monte nettement pendant la période de stress** (pic d'environ 29 % en mars 2024). Le fonds diversifié reste environ deux fois plus bas.

### Exercice 3.2 : moyennes mobiles et croisements

**Avant de coder.** On compare la moyenne mobile à 50 jours (MM50) et celle à 200 jours (MM200). `signal` est vrai quand MM50 est au-dessus de MM200. En passant `signal` en entiers (0/1), `diff()` renvoie ±1 à chaque changement ; `abs().sum()` compte donc les croisements. On ignore les 199 premiers jours, où la MM200 n'existe pas encore.

Pour `fonds_actions` :

1. Calculez les moyennes mobiles à 50 et 200 jours de la VL.
2. Tracez la VL et les deux moyennes.
3. Comptez le nombre de croisements.

<details><summary>Correction</summary>

```python
v = vl["fonds_actions"]                                       # VL du fonds actions
ma50 = v.rolling(50).mean()                                   # moyenne mobile sur 50 jours
ma200 = v.rolling(200).mean()                                 # moyenne mobile sur 200 jours

pd.DataFrame({"VL": v, "MM50": ma50, "MM200": ma200}).plot(title="Fonds actions : moyennes mobiles")   # trois courbes
plt.show()                                                    # affiche

signal = (ma50 > ma200)                                       # vrai si la moyenne courte est au-dessus de la longue
valide = ma200.notna()                                        # notna : vrai là où MM200 existe (on ignore les 199 premiers jours)
croisements = signal[valide].astype(int).diff().abs().sum()   # astype(int) : vrai/faux -> 1/0 ; diff : changement ; abs().sum() : nombre de changements
print("Nombre de croisements :", int(croisements))
```

</details>

### Exercice 3.3 : corrélation glissante

**Avant de coder.** La **corrélation** mesure à quel point deux séries évoluent ensemble : +1 (toujours dans le même sens), 0 (aucun lien), -1 (sens opposés). La corrélation **glissante** sur 63 jours (≈ 3 mois) montre si ce lien est stable. Un fonds actions très corrélé à son indice offre peu de diversification.

Calculez et tracez la corrélation glissante sur 63 jours entre `fonds_actions` et `indice_europe`, puis entre `fonds_diversifie` et `indice_europe`.

<details><summary>Correction</summary>

```python
corr63 = pd.DataFrame({                                                                   # tableau de deux colonnes
    "actions_vs_indice":    ret["fonds_actions"].rolling(63).corr(ret["indice_europe"]),     # corrélation sur les 63 derniers jours
    "diversifie_vs_indice": ret["fonds_diversifie"].rolling(63).corr(ret["indice_europe"]),
})
corr63.plot(title="Corrélation glissante à 63 jours")           # deux courbes
plt.show()                                                      # affiche
print(corr63.mean().round(3))                                   # corrélation moyenne de chaque courbe
```

</details>

**Ce que vous devez constater** : les deux corrélations sont très élevées (environ **0,98** pour les actions et **0,96** pour le diversifié) et stables : ces fonds suivent bien l'indice.

# Module 4 : Rééchantillonnage et performance calendaire

## Avant de coder

**`resample`** regroupe les observations quotidiennes par **période** (mois, trimestre, année), comme `groupby` mais en tenant compte du temps. Sur des rendements, on **compose** les rendements du mois : `(1 + ret).resample("ME").prod() - 1` donne la **performance de chaque mois**.

**Codes de fréquence** : `"ME"` = fin de mois (`"M"` dans les versions de pandas antérieures à 2.2) ; `"YE"` = fin d'année.

**Performance calendaire** : c'est la performance **année civile par année civile** (janvier à décembre). L'année en cours est partielle : on parle de performance depuis le début de l'année, ou **YTD** (*Year To Date*).

### Exercice 4.1 : performance mensuelle

1. Calculez la performance mensuelle de chaque série.
2. Identifiez le pire mois du `fonds_actions`.
3. Tracez les performances mensuelles du `fonds_actions` en barres.

<details><summary>Correction</summary>

```python
perf_mensuelle = (1 + ret).resample("ME").prod() - 1     # regroupe par mois, compose les (1 + rendement) du mois, retire 1
print(perf_mensuelle.tail().round(4))                    # les 5 derniers mois
print("Pire mois :", perf_mensuelle["fonds_actions"].idxmin().strftime("%Y-%m"),    # strftime : met la date au format année-mois
      round(perf_mensuelle["fonds_actions"].min(), 4))

perf_mensuelle["fonds_actions"].plot(kind="bar", figsize=(12, 4), title="Performance mensuelle du fonds actions")   # barres
plt.xticks(range(0, len(perf_mensuelle), 6),                                        # on n'affiche qu'une étiquette sur 6, pour la lisibilité
           perf_mensuelle.index.strftime("%Y-%m")[::6], rotation=45)                # étiquettes année-mois, inclinées
plt.show()                                                                          # affiche
```

</details>

### Exercice 4.2 : performance par année civile

**Avant de coder.** On regroupe les rendements par **année** (`ret.index.year`) et on compose.

Calculez la performance par année civile de chaque série. Que représente la dernière ligne (2026) ?

<details><summary>Correction</summary>

```python
perf_annuelle = (1 + ret).groupby(ret.index.year).prod() - 1    # groupby sur l'année de chaque date, puis composition des rendements
print((perf_annuelle * 100).round(2))                           # en pourcentage
# 2026 est une année partielle : performance depuis le début de l'année (YTD) au 30/11/2026.
```

</details>

### Exercice 4.3 : VL de fin de mois

**Avant de coder.** Deuxième méthode : prendre la **dernière VL de chaque mois** (`resample("ME").last()`) puis calculer la variation d'un mois à l'autre avec `pct_change`. Elle doit donner la même chose que l'exercice 4.1, sauf pour le premier mois (il manque la VL du mois précédent).

<details><summary>Correction</summary>

```python
vl_mensuelle = vl.resample("ME").last()                  # dernière VL de chaque mois
perf_m2 = vl_mensuelle.pct_change().dropna()             # variation d'un mois sur l'autre ; le premier mois est supprimé (pas de mois précédent)
comparaison = (perf_mensuelle.iloc[1:] - perf_m2).abs().max()    # on retire le premier mois de 4.1 pour comparer à armes égales
print(comparaison.round(6))                              # écart maximal : proche de 0, les deux méthodes sont équivalentes
```

</details>

# Module 5 : Risque, drawdown et VaR

## Avant de coder : trois mesures du risque

**1. Le drawdown (« perte depuis le sommet »).** À chaque date, on compare la VL au **plus haut atteint jusque-là**. Si la VL vaut 80 et que son plus haut historique est 100, le drawdown est de **-20 %**. Le **maximum drawdown** est le **pire** de ces écarts : la plus grande chute subie par un investisseur qui aurait acheté au sommet. Contrairement à la volatilité, il mesure la **douleur réelle** d'une baisse prolongée. En pandas : `vl / vl.cummax() - 1`, où `cummax()` donne le plus haut atteint jusque-là.

**2. La VaR historique à 95 %.** C'est le **quantile à 5 %** des rendements quotidiens observés : le rendement en dessous duquel on tombe dans 5 % des jours, soit environ un jour sur vingt. Elle se calcule **directement sur les données** (VaR *historique*). La VaR *paramétrique* suppose au contraire que les rendements suivent une **loi normale** de même moyenne et d'écart-type (`stats.norm.ppf`). Comparer les deux teste l'hypothèse de normalité.

**3. La forme de la distribution.**
- **Asymétrie** (*skew*) : 0 si la distribution est symétrique ; négative si les grosses pertes sont plus fréquentes que les gros gains.
- **Aplatissement** (*kurtosis*, en excès) : 0 pour une loi normale ; **positif** si les valeurs extrêmes sont plus fréquentes que la normale prévoit (« queues épaisses »), ce qui signifie que la VaR normale **sous-estime** le risque.

### Exercice 5.1 : drawdown

1. Calculez le drawdown de chaque série avec `cummax`.
2. Donnez le maximum drawdown et sa date pour chaque série.
3. Tracez le drawdown de `fonds_actions` et `indice_europe`.

<details><summary>Correction</summary>

```python
drawdown = vl / vl.cummax() - 1                    # VL divisée par son plus haut historique, moins 1 : 0 au sommet, négatif en dessous
mdd = drawdown.min()                               # le pire drawdown de chaque série (maximum drawdown)
date_mdd = drawdown.idxmin()                       # la date du creux de chaque série
print(pd.DataFrame({"max_drawdown": mdd.round(4), "date": date_mdd.dt.date}))   # tableau récapitulatif

drawdown[["fonds_actions", "indice_europe"]].plot(title="Drawdown")      # courbes de drawdown des deux séries
plt.fill_between(drawdown.index, drawdown["fonds_actions"], 0, alpha=0.2)   # colorie l'aire entre la courbe du fonds actions et zéro
plt.show()                                                              # affiche
```

</details>

**Ce que vous devez constater** : le maximum drawdown du fonds actions est d'environ **-43 %**, contre **-36 %** pour l'indice (il amplifie), -14 % pour le diversifié, et quasi nul pour le monétaire (sa VL ne baisse presque jamais).

### Exercice 5.2 : VaR historique et VaR normale

**Avant de coder.** Pour chaque fonds, on compare :
- la VaR **historique** : `s.quantile(0.05)` (le rendement sous lequel se trouvent 5 % des jours) ;
- la VaR **normale** : `stats.norm.ppf(0.05, moyenne, écart-type)` (le même quantile, mais calculé avec la loi normale de même moyenne et même écart-type que les rendements, comme à l'atelier 2).

Calculez les deux pour `fonds_actions` et `fonds_diversifie`, puis comparez.

<details><summary>Correction</summary>

```python
res = {}                                                          # dictionnaire des résultats
for nom in ["fonds_actions", "fonds_diversifie"]:                 # on traite les deux fonds l'un après l'autre
    s = ret[nom]                                                  # rendements quotidiens du fonds
    var_hist = s.quantile(0.05)                                   # VaR historique : quantile à 5 % des rendements observés
    var_norm = stats.norm.ppf(0.05, s.mean(), s.std())            # VaR normale : quantile à 5 % de la loi normale ajustée
    res[nom] = {"VaR_hist_95": var_hist, "VaR_normale_95": var_norm}
print(pd.DataFrame(res).T.round(4))                               # tableau : un fonds par ligne
# Interprétation : dans 95 % des jours, la perte ne dépasse pas la VaR (en valeur absolue).
# Un écart important entre les deux méthodes signalerait un écart à la normalité.
```

</details>

**Ce que vous devez constater** : pour le fonds actions, la VaR est d'environ **-1,9 %** par jour dans les deux méthodes : les deux méthodes concordent car les rendements simulés sont proches d'une loi normale.

### Exercice 5.3 : forme de la distribution

**Avant de coder.** `skew()` donne l'asymétrie et `kurt()` l'aplatissement en excès. On trace aussi l'histogramme des rendements du fonds actions avec, en rouge, la loi normale de même moyenne et écart-type : si les barres dépassent la courbe dans les extrémités, les queues sont épaisses.

<details><summary>Correction</summary>

```python
print(pd.DataFrame({"skew": ret.skew(), "kurtosis": ret.kurt()}).round(3))     # asymétrie et aplatissement de chaque série

s = ret["fonds_actions"]                                          # rendements du fonds actions
x = np.linspace(s.min(), s.max(), 300)                            # 300 points pour tracer la courbe théorique
plt.hist(s, bins=60, density=True, alpha=0.6, label="Rendements")             # histogramme observé (normalisé)
plt.plot(x, stats.norm.pdf(x, s.mean(), s.std()), "r", label="Normale")       # densité de la loi normale de mêmes paramètres
plt.title("Rendements quotidiens du fonds actions")               # titre
plt.legend()                                                      # légende
plt.show()                                                        # affiche
# La période de stress injectée épaissit légèrement les queues : kurtosis un peu supérieure à 0.
```

</details>

# Module 6 : Comparaison à l'indice

## Avant de coder : les indicateurs d'un gérant actif

Un gérant dont la mission est de battre un indice est jugé **par rapport à cet indice**. Quatre indicateurs :

| Indicateur | Ce qu'il mesure | Lecture |
|---|---|---|
| **Corrélation** | si le fonds évolue dans le même sens que l'indice | proche de 1 : le fonds suit l'indice |
| **Bêta** | la **sensibilité** : de combien le fonds bouge quand l'indice bouge de 1 % | bêta de 1,05 : amplifie un peu l'indice ; 0,5 : réagit moitié moins |
| **Tracking error** | l'**écart-type de la différence** de rendement entre le fonds et l'indice (annualisé) | faible : fonds proche de l'indice ; élevée : fonds qui s'en écarte |
| **Ratio d'information** | le surplus de rendement annuel par rapport à l'indice, rapporté à la tracking error | positif et élevé : le gérant crée de la valeur par unité d'écart pris |

**Le rendement actif** d'un jour est la différence entre le rendement du fonds et celui de l'indice. L'écart-type de cette différence est la tracking error quotidienne ; on l'annualise par √252.

**Le bêta, visuellement** : sur un nuage de points « rendement de l'indice » (horizontal) contre « rendement du fonds » (vertical), le bêta est la **pente de la droite** qui passe au milieu du nuage.

### Exercice 6.1 : indicateurs relatifs

**Avant de coder.** On écrit une petite **fonction** `rendement_annualise` : elle transforme une série de rendements quotidiens en rendement annuel moyen, en composant les rendements puis en ramenant à 252 jours. On calcule ensuite, pour chaque fonds :
- la corrélation avec l'indice : `ret[f].corr(ret["indice_europe"])` ;
- le bêta : covariance(fonds, indice) divisée par variance(indice) ;
- la tracking error annualisée ;
- le ratio d'information.

Pour chaque fonds, calculez ces quatre indicateurs.

<details><summary>Correction</summary>

```python
fonds = ["fonds_actions", "fonds_diversifie", "fonds_monetaire"]      # les trois fonds à évaluer

def rendement_annualise(s):
    """Rendement annualisé d'une série de rendements quotidiens."""
    return (1 + s).prod() ** (252 / len(s)) - 1                      # on compose tous les rendements, puis on ramène à 252 jours

rend_idx = rendement_annualise(ret["indice_europe"])                 # rendement annuel de l'indice
lignes = {}                                                          # dictionnaire des résultats
for f in fonds:                                                      # un fonds après l'autre
    actif = ret[f] - ret["indice_europe"]                            # rendement actif quotidien : fonds - indice
    te = actif.std() * np.sqrt(252)                                  # tracking error : écart-type de l'écart, annualisé
    beta = ret[f].cov(ret["indice_europe"]) / ret["indice_europe"].var()    # bêta = covariance(fonds, indice) / variance(indice)
    info = (rendement_annualise(ret[f]) - rend_idx) / te             # ratio d'information : surplus annuel / tracking error
    lignes[f] = {"correlation": ret[f].corr(ret["indice_europe"]),   # corrélation avec l'indice
                 "beta": beta, "tracking_error": te, "ratio_information": info}
print(pd.DataFrame(lignes).T.round(3))                               # un fonds par ligne
# Le bêta du fonds actions est proche de 1,05 et celui du diversifié proche de 0,50 (valeurs de la simulation).
```

</details>

**Ce que vous devez constater** : le fonds actions a un **bêta de 1,05**, une corrélation de 0,98 et une tracking error faible (environ 3,6 %) : il suit l'indice de près. Le fonds diversifié a un bêta d'environ **0,50** et une tracking error plus élevée (9 %) : il s'écarte davantage de l'indice, par construction. Le monétaire n'a aucun lien avec l'indice (bêta et corrélation proches de 0). Son ratio d'information n'a pas de sens comme mesure de talent : il compare un fonds sans risque à un indice actions.

### Exercice 6.2 : nuage de rendements et lecture du bêta

**Avant de coder.** `np.polyfit(x, y, 1)` calcule la **droite de régression** : elle renvoie la **pente** (le bêta) et l'**ordonnée à l'origine** (une approximation de l'alpha quotidien). On trace le nuage de points et la droite.

Tracez le nuage des rendements quotidiens de `fonds_actions` en fonction de l'indice, avec la droite. Que représente la pente ?

<details><summary>Correction</summary>

```python
x = ret["indice_europe"]                                  # rendements de l'indice (axe horizontal)
y = ret["fonds_actions"]                                  # rendements du fonds actions (axe vertical)
pente, ordonnee = np.polyfit(x, y, 1)                     # droite qui passe au plus près du nuage : y = pente * x + ordonnée

plt.scatter(x, y, s=5, alpha=0.4)                         # nuage de points, petits et transparents
plt.plot(x, pente * x + ordonnee, "r", label=f"pente (bêta) = {pente:.2f}")     # la droite, en rouge, avec la pente en légende
plt.xlabel("Rendement de l'indice")                       # axe horizontal
plt.ylabel("Rendement du fonds actions")                  # axe vertical
plt.legend()                                              # légende
plt.show()                                                # affiche
# La pente est le bêta : sensibilité du fonds aux mouvements de l'indice.
# L'ordonnée à l'origine (quotidienne) approxime l'alpha.
```

</details>

# Module 7 : Mini-projet, fiche risque/performance

## Avant de coder

**Contexte.** Votre responsable demande une **fiche mensuelle** pour le comité de suivi des fonds. Elle doit résumer, pour chaque fonds, la performance et le risque en un seul tableau.

**Le contenu de la fiche**

| Indicateur | Ce que c'est | Comment le lire |
|---|---|---|
| Performance annualisée | le rendement moyen par an | plus c'est haut, mieux c'est |
| Volatilité | l'écart-type annualisé des rendements | plus c'est haut, plus le fonds est instable |
| Maximum drawdown | la pire chute depuis un sommet | la douleur maximale d'un investisseur |
| VaR historique 95 % à 1 jour | la perte quotidienne dépassée un jour sur vingt | le risque « normal » du quotidien |
| **Ratio de Sharpe** | (performance - taux sans risque) / volatilité | le rendement obtenu **par unité de risque** ; ici, taux sans risque de 2 % |
| Bêta | la sensibilité à l'indice | 1 = comme l'indice |
| Tracking error | l'écart typique à l'indice | mesure l'indépendance du gérant |

**Livrables** : le tableau `fiche`, un graphique à deux panneaux (performance cumulée et drawdown), l'export CSV et **3 lignes de commentaire**.

**Grille** : calculs corrects /8, graphique lisible /4, export /2, commentaire /4, lisibilité du code /2.

### Mini-projet

Construisez `fiche`, exportez `fiche_risque_performance.csv` et tracez le graphique.

<details><summary>Correction</summary>

```python
rf = 0.02                                                       # taux sans risque annuel de 2 %
lignes = {}                                                     # dictionnaire des résultats, un par série
for f in ["indice_europe", "fonds_actions", "fonds_diversifie", "fonds_monetaire"]:   # on traite les 4 séries
    s = ret[f]                                                  # rendements quotidiens de la série
    perf_ann = (1 + s).prod() ** (252 / len(s)) - 1             # rendement annualisé
    vol_ann = s.std() * np.sqrt(252)                            # volatilité annualisée
    lignes[f] = {
        "perf_annualisee": perf_ann,
        "volatilite": vol_ann,
        "max_drawdown": drawdown[f].min(),                      # pire drawdown (calculé à l'exercice 5.1)
        "VaR_95_1j": s.quantile(0.05),                          # VaR historique à 95 % sur 1 jour
        "sharpe": (perf_ann - rf) / vol_ann,                    # rendement au-delà du taux sans risque, par unité de risque
        "beta": s.cov(ret["indice_europe"]) / ret["indice_europe"].var(),            # sensibilité à l'indice
        "tracking_error": (s - ret["indice_europe"]).std() * np.sqrt(252),           # écart annualisé à l'indice
    }
fiche = pd.DataFrame(lignes).T.round(4)                         # un tableau : une ligne par série, arrondi à 4 décimales
fiche.to_csv("fiche_risque_performance.csv")                    # export CSV
print(fiche)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)   # deux graphiques l'un sous l'autre, avec le même axe des dates
perf.plot(ax=ax1, title="Performance cumulée")                  # panneau du haut : performance cumulée (calculée à l'exercice 2.2)
drawdown.plot(ax=ax2, title="Drawdown", legend=False)           # panneau du bas : drawdown
plt.tight_layout()                                              # ajuste les marges
plt.show()                                                      # affiche
# Commentaire : le fonds actions suit l'indice (bêta proche de 1,05) mais amplifie son drawdown (environ -43 % contre -36 %).
# Le diversifié réduit volatilité et drawdown. Le monétaire est quasi sans risque : son ratio de Sharpe,
# calculé avec une volatilité minuscule, est peu significatif.
```

</details>

# Module 8 : QCM de validation

1. `vl.pct_change()` calcule : a) la VL moyenne b) \(VL_t/VL_{t-1}-1\) c) la différence absolue d) le log de la VL
2. La volatilité d'un fonds est : a) son rendement moyen b) l'écart-type de ses rendements c) sa VL maximale d) sa corrélation avec l'indice
3. Pour annualiser une volatilité quotidienne : a) × 252 b) × \(\sqrt{252}\) c) ÷ 252 d) × 12
4. `vl.loc["2025-03":"2025-06"]` : a) exclut juin b) inclut juin c) renvoie une erreur d) sélectionne par position
5. `ffill()` : a) supprime les NaN b) remplace par la dernière valeur connue c) remplace par la moyenne d) trie la série
6. Le maximum drawdown est : a) la plus forte hausse b) la pire baisse depuis un sommet c) l'écart-type d) le quantile à 5 %
7. `(1 + ret).resample("ME").prod() - 1` donne : a) la moyenne mensuelle b) la performance mensuelle composée c) la volatilité mensuelle d) la VaR mensuelle
8. Un fonds de bêta 0,5 face à son indice : a) bouge deux fois plus que l'indice b) bouge deux fois moins que l'indice c) bouge à l'opposé de l'indice d) n'a pas de risque
9. La tracking error mesure : a) le rendement du fonds b) l'écart typique entre le fonds et son indice c) la perte maximale d) le taux sans risque
10. Une kurtosis supérieure à 0 indique : a) des queues plus épaisses que la normale b) une distribution plate c) l'absence de risque d) une asymétrie positive

<details><summary>Correction</summary>

**Corrigé** : 1-b, 2-b, 3-b, 4-b, 5-b, 6-b, 7-b, 8-b, 9-b, 10-a.

</details>

## Bonnes pratiques

- Vérifier que l'index est bien un `DatetimeIndex`, trié et sans doublon.
- Traiter les valeurs manquantes **avant** de calculer des rendements.
- Ne pas mélanger rendements simples (qui se **composent** par produit) et logarithmiques (qui s'**additionnent**).
- Documenter les conventions : 252 jours, taux sans risque, niveau de confiance de la VaR.
- Ne pas se contenter de la volatilité : regarder aussi le **drawdown** et la **VaR**.
- Avec des données réelles, vérifier la période, la devise des VL et le traitement des dividendes.

## Extensions possibles

- Décomposition tendance/saisonnalité (`statsmodels.tsa.seasonal_decompose`).
- Autocorrélation et tests de stationnarité.
- Modèles ARIMA et GARCH pour la volatilité.
- Backtest d'une stratégie de croisement de moyennes mobiles avec coûts de transaction.
- Prévision de flux ou de VL avec scikit-learn.
