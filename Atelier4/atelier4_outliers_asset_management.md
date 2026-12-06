# Atelier 4 : Détection et traitement des outliers dans les données de gestion d'actifs

**Public** : gérants d'actifs, analystes, risk managers, équipes qualité de données (niveau débutant à intermédiaire)
**Durée** : 1/2 journée à 1 journée (environ 5 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections
**Prérequis** : Atelier 1 (pandas), Atelier 2 (lois de probabilité), Atelier 3 (séries temporelles)

**Contexte fil rouge** : dans un gérant d'actifs, une seule donnée aberrante (une VL mal saisie, un encours en mauvaise unité, un ticket de souscription erroné) peut fausser une moyenne, une volatilité, un ratio de Sharpe ou un classement de fonds. Cet atelier apprend à les détecter, à décider s'il s'agit d'une erreur ou d'un événement réel, puis à les traiter.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les seuils (2σ, 1,5×IQR, 3,5 en score robuste) sont des conventions pédagogiques à adapter à chaque jeu de données.

## Objectifs pédagogiques

1. Mesurer l'impact d'un outlier sur la moyenne, l'écart-type et un histogramme.
2. Implémenter `reject_outliers` (médiane ± 2σ) et comprendre sa limite : l'écart-type est lui-même faussé par l'outlier.
3. Comparer plusieurs méthodes : écart-type, IQR (Tukey), MAD (score robuste), winsorisation.
4. Expliquer pourquoi la médiane est plus robuste que la moyenne.
5. Détecter les VL erronées dans une série temporelle (filtre de Hampel, test d'aller-retour).
6. Distinguer une erreur de donnée d'un événement de marché réel.
7. Détecter des anomalies par classe d'actifs (`groupby`, `transform`) et choisir un traitement : supprimer, corriger, plafonner ou signaler.
8. Produire un rapport de qualité de données exportable.

## Fil rouge avec les ateliers précédents

| Atelier | Notion | Reprise |
|---|---|---|
| 1 | `groupby`, `merge`, filtres booléens | détection par classe d'actifs |
| 2 | loi normale, quantiles | intervalle ± 2σ, probabilité de faux positifs |
| 3 | rendements, volatilité, drawdown | impact d'une VL erronée sur le risque |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place | 10 min |
| 1 | Impact d'un outlier sur les statistiques | 50 min |
| 2 | Méthodes de détection et `reject_outliers` | 80 min |
| 3 | Outliers dans une série de VL | 70 min |
| 4 | Outliers dans un univers de fonds | 50 min |
| 5 | Mini-projet : rapport de qualité de données | 40 min |
| 6 | QCM et bilan | 20 min |

## Module 0 : Mise en place

```python
import numpy as np                   # tirages et calcul numérique
import pandas as pd                  # tableaux et séries temporelles
import matplotlib.pyplot as plt      # graphiques
from scipy import stats              # median_abs_deviation, normal

rng = np.random.default_rng(42)      # graine : résultats reproductibles
```

## Module 1 : Impact d'un outlier (atelier source)

**Contexte** : on analyse le montant (en €) des tickets de souscription de 10 000 clients. La plupart suivent une loi normale de moyenne 27 000 € et d'écart-type 15 000 €. Une saisie erronée ajoute un ticket d'un milliard d'euros.

> Une loi normale produit quelques montants négatifs, irréalistes pour un ticket. On les conserve ici pour rester fidèle à l'énoncé : c'est une première anomalie que vous pourrez signaler à l'exercice 2.4.

### Exercice 1.1 : génération des données

1. Générez 10 000 montants suivant une loi normale (moyenne 27 000, écart-type 15 000).
2. Ajoutez un montant aberrant de 1 000 000 000.
3. Affichez le nombre de valeurs et le maximum.

<details><summary>Correction</summary>

```python
montants = rng.normal(27000, 15000, 10000)       # 10 000 tickets "normaux"
montants = np.append(montants, [1_000_000_000])   # un ticket erroné : 1 milliard d'euros

print(len(montants))              # 10 001 valeurs
print(f"{montants.max():,.0f}")   # le maximum est l'outlier
```

</details>

### Exercice 1.2 : histogramme

Tracez l'histogramme de `montants`. Que constatez-vous ?

<details><summary>Correction</summary>

```python
plt.hist(montants, bins=50)
plt.title("Tickets de souscription avec un outlier")
plt.xlabel("Montant (EUR)")
plt.show()
# Constat : l'axe des x s'étend jusqu'à 1 milliard, donc toute la distribution réelle
# est écrasée dans une seule barre et devient illisible.
```

</details>

### Exercice 1.3 : impact sur les statistiques

Calculez moyenne, médiane et écart-type. Comparez avec les valeurs sans l'outlier (`montants[:-1]`).

<details><summary>Correction</summary>

```python
avec = pd.Series(montants)
sans = pd.Series(montants[:-1])     # sans le dernier élément = l'outlier

comparaison = pd.DataFrame({
    "avec_outlier": [avec.mean(), avec.median(), avec.std()],
    "sans_outlier": [sans.mean(), sans.median(), sans.std()],
}, index=["moyenne", "médiane", "écart_type"])
print(comparaison.round(0))
# La moyenne passe d'environ 27 000 à plus de 120 000 ; l'écart-type explose (plus de 10 millions).
# La médiane ne bouge presque pas.
```

</details>

## Module 2 : Méthodes de détection et traitement

**Rappels**
- **Règle ± kσ** : valeurs hors de [médiane − kσ, médiane + kσ].
- **IQR (Tukey)** : hors de [Q1 − 1,5·IQR, Q3 + 1,5·IQR].
- **MAD (score robuste)** : \(z = (x - \text{médiane}) / (1{,}4826 \times \text{MAD})\), outlier si \(|z| > 3{,}5\).
- **Winsorisation** : on ramène les valeurs extrêmes aux percentiles 1 % et 99 % au lieu de les supprimer.

### Exercice 2.1 : la fonction `reject_outliers`

Implémentez `reject_outliers(data, m=2)` qui calcule la médiane et l'écart-type, puis ne garde que les valeurs dans [médiane − m·σ, médiane + m·σ]. Appliquez-la à `montants`, tracez l'histogramme et recalculez la moyenne.

<details><summary>Correction</summary>

```python
def reject_outliers(data, m=2):
    """Filtre les valeurs hors de [médiane - m*sigma, médiane + m*sigma]."""
    data = np.asarray(data)
    mediane = np.median(data)       # centre robuste
    sigma = np.std(data)            # attention : sigma est lui-même influencé par les outliers
    return data[(data >= mediane - m * sigma) & (data <= mediane + m * sigma)]

nettoyes = reject_outliers(montants)
print(len(montants), "->", len(nettoyes))
print("Moyenne avant :", round(montants.mean()), "| après :", round(nettoyes.mean()))

plt.hist(nettoyes, bins=50)
plt.title("Tickets après reject_outliers")
plt.xlabel("Montant (EUR)")
plt.show()
```

</details>

### Exercice 2.2 : la limite de la règle ± 2σ

1. Quelle est la valeur de σ calculée sur `montants` (avec l'outlier) ? Quel est l'intervalle accepté ?
2. Ajoutez trois anomalies plus modérées : 250 000, 300 000 et -150 000. Appliquez `reject_outliers`. Sont-elles détectées ?

<details><summary>Correction</summary>

```python
sigma_contamine = np.std(montants)
mediane = np.median(montants)
print(f"sigma = {sigma_contamine:,.0f}")
print(f"intervalle = [{mediane - 2*sigma_contamine:,.0f} ; {mediane + 2*sigma_contamine:,.0f}]")
# sigma vaut environ 10 millions : l'intervalle va de -20 M à +20 M, donc quasi tout est accepté.

donnees = np.append(montants, [250_000, 300_000, -150_000])
restantes = reject_outliers(donnees)
print("Anomalies modérées encore présentes :", [v for v in (250_000, 300_000, -150_000) if v in restantes])
# Elles ne sont PAS détectées : l'écart-type gonflé par l'outlier masque les autres anomalies.
# On parle d'effet de masquage.
```

</details>

### Exercice 2.3 : comparer quatre méthodes

Sur `donnees` (4 anomalies), écrivez des fonctions renvoyant un masque booléen (True = outlier) pour :

1. la règle ± 2σ,
2. l'IQR (1,5),
3. le score robuste MAD (seuil 3,5),
4. un contrôle itératif : appliquer ± 3σ en recalculant σ après chaque suppression jusqu'à stabilité.

Comparez le nombre d'outliers détectés et si les 4 anomalies sont repérées.

<details><summary>Correction</summary>

```python
def masque_sigma(x, m=2):
    x = np.asarray(x); med, s = np.median(x), np.std(x)
    return (x < med - m * s) | (x > med + m * s)

def masque_iqr(x, k=1.5):
    x = np.asarray(x)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)

def masque_mad(x, seuil=3.5):
    x = np.asarray(x)
    mad = stats.median_abs_deviation(x, scale="normal")   # MAD ramené à l'échelle d'un écart-type
    return np.abs(x - np.median(x)) / mad > seuil

def masque_iteratif(x, m=3):
    x = np.asarray(x)
    garde = np.ones(len(x), dtype=bool)                   # True = valeur conservée
    while True:
        med, s = np.median(x[garde]), np.std(x[garde])
        nouveau = (x >= med - m * s) & (x <= med + m * s) & garde
        if nouveau.sum() == garde.sum():                  # plus de changement : on s'arrête
            break
        garde = nouveau
    return ~garde

anomalies = np.array([250_000, 300_000, -150_000, 1_000_000_000])
resultats = {}
for nom, f in [("sigma_2", masque_sigma), ("IQR_1.5", masque_iqr),
               ("MAD_3.5", masque_mad), ("iteratif_3sigma", masque_iteratif)]:
    m = f(donnees)
    resultats[nom] = {"nb_outliers": int(m.sum()),
                      "anomalies_reperees": int(np.isin(anomalies, donnees[m]).sum())}
print(pd.DataFrame(resultats).T)
# sigma_2 : seulement l'outlier géant. IQR : repère les 4 mais signale aussi environ 1 % de valeurs normales
# (faux positifs, environ 1 %). MAD : repère les 4 avec peu de faux positifs. Itératif : repère les 4 mais
# supprime davantage de valeurs normales qu'un seuil robuste.
```

</details>

### Exercice 2.4 : traiter plutôt que supprimer

1. Winsorisez `donnees` aux percentiles 1 % et 99 % (`np.clip`) et comparez moyenne et écart-type.
2. Signalez les montants négatifs (règle métier) : combien y en a-t-il ?
3. Résumez pour chaque approche (supprimer, plafonner, signaler) un cas où vous la choisiriez.

<details><summary>Correction</summary>

```python
bas, haut = np.percentile(donnees, [1, 99])
winsorise = np.clip(donnees, bas, haut)                   # ramène les extrêmes aux bornes
print(f"Moyenne brute : {donnees.mean():,.0f} | winsorisée : {winsorise.mean():,.0f}")
print(f"Écart-type brut : {donnees.std():,.0f} | winsorisé : {winsorise.std():,.0f}")

negatifs = donnees < 0                                     # règle métier : un ticket est positif
print("Montants négatifs :", int(negatifs.sum()))

# Supprimer : donnée manifestement erronée (milliard d'euros saisi par erreur).
# Plafonner : on veut garder la ligne et limiter l'influence (ex. calcul de moyenne de gamme).
# Signaler : cas ambigu (gros ticket institutionnel légitime ?) à faire valider par le métier.
```

</details>

### Exercice 2.5 : pourquoi la médiane est plus robuste

Mesurez la moyenne et la médiane de `montants[:-1]` en remplaçant progressivement 1, 10, 100 valeurs par 1 milliard. Que constatez-vous ?

<details><summary>Correction</summary>

```python
base = montants[:-1].copy()
lignes = []
for k in [0, 1, 10, 100]:
    x = base.copy()
    x[:k] = 1_000_000_000                                  # k valeurs corrompues
    lignes.append({"nb_outliers": k, "moyenne": x.mean(), "médiane": np.median(x)})
print(pd.DataFrame(lignes).round(0))
# La moyenne est immédiatement tirée vers le haut dès 1 outlier. La médiane ne change presque pas
# tant que moins de la moitié des données est corrompue : on dit que son point de rupture est de 50 %.
```

</details>

## Module 3 : Outliers dans une série de VL

**Contexte** : une VL mal saisie (valeur multipliée ou divisée par 10) crée un rendement énorme suivi d'un rendement opposé le lendemain. À ne pas confondre avec un vrai krach, qui ne se « corrige » pas le lendemain.

```python
# VL simulée sur 2024-2026 avec 3 erreurs de saisie
dates = pd.bdate_range("2024-01-01", "2026-11-30")
r = rng.normal(0.0004, 0.009, len(dates))
vl = pd.Series(100 * np.cumprod(1 + r), index=dates, name="VL")
vl_vraie = vl.copy()                          # copie de référence, utile pour vérifier nos corrections

vl.iloc[150] = vl.iloc[150] * 10              # VL multipliée par 10
vl.iloc[400] = vl.iloc[400] / 10              # VL divisée par 10
vl.iloc[600] = vl.iloc[600] * 1.5             # VL gonflée de 50 %
erreurs_reelles = vl.index[[150, 400, 600]]
print(erreurs_reelles.date)
```

### Exercice 3.1 : impact sur le risque

1. Tracez la VL (échelle logarithmique) et repérez les erreurs.
2. Calculez la volatilité annualisée et le maximum drawdown avec la VL erronée puis avec la VL vraie.

<details><summary>Correction</summary>

```python
vl.plot(logy=True, title="VL avec erreurs de saisie")
plt.show()

def stats_risque(serie):
    ret = serie.pct_change().dropna()
    vol = ret.std() * np.sqrt(252)                         # volatilité annualisée
    mdd = (serie / serie.cummax() - 1).min()               # maximum drawdown
    return pd.Series({"volatilité": vol, "max_drawdown": mdd})

print(pd.DataFrame({"VL erronée": stats_risque(vl), "VL vraie": stats_risque(vl_vraie)}).round(4))
# Trois erreurs suffisent à multiplier la volatilité par plus de 50 et à porter le drawdown à près de -99 %.
```

</details>

### Exercice 3.2 : détecter par le rendement

1. Calculez les rendements quotidiens.
2. Repérez avec un score robuste MAD (seuil 6) les rendements anormaux.
3. Quels jours sont signalés ? Retrouve-t-on les 3 erreurs ?

<details><summary>Correction</summary>

```python
ret = vl.pct_change().dropna()
mad = stats.median_abs_deviation(ret, scale="normal")
z = (ret - ret.median()) / mad                             # score robuste
suspects = ret[z.abs() > 6]
print(suspects.round(4))
# Une erreur ponctuelle apparaît sur 2 jours consécutifs : le jour de l'erreur et le lendemain (retour à la normale).
```

</details>

### Exercice 3.3 : distinguer erreur et événement réel

Écrivez un test d'aller-retour : pour un jour t suspect, si \((1+r_t)(1+r_{t+1}) \approx 1\) (à 5 % près), la VL du jour t est probablement erronée. Appliquez-le aux jours suspects.

<details><summary>Correction</summary>

```python
r_suiv = ret.shift(-1)                                     # rendement du lendemain
aller_retour = ((1 + ret) * (1 + r_suiv) - 1).abs() < 0.05 # le lendemain annule le mouvement (5 % = environ 3 écarts-types d'un mouvement sur 2 jours)

jours_erreur = ret.index[(z.abs() > 6) & aller_retour]
print("Jours détectés :", jours_erreur.date)
print("Erreurs réelles :", erreurs_reelles.date)
# Un vrai krach n'est pas annulé le lendemain : il serait signalé par le score robuste
# mais pas par le test d'aller-retour. On le conserve et on le fait valider par un humain.
```

</details>

### Exercice 3.4 : filtre de Hampel et correction

1. Implémentez un filtre de Hampel sur la VL : médiane glissante centrée (11 jours) et MAD glissant ; outlier si l'écart dépasse 6 fois le MAD normalisé.
2. Remplacez les VL détectées par interpolation linéaire.
3. Comparez volatilité et drawdown avant et après correction.

<details><summary>Correction</summary>

```python
fenetre = 11
med = vl.rolling(fenetre, center=True, min_periods=1).median()
mad = (vl - med).abs().rolling(fenetre, center=True, min_periods=1).median() * 1.4826
hampel = (vl - med).abs() > 6 * mad                        # True = VL suspecte
print("VL suspectes :", vl.index[hampel].date)

vl_corrigee = vl.mask(hampel).interpolate()                # on efface puis on interpole
print(pd.DataFrame({"erronée": stats_risque(vl),
                    "corrigée": stats_risque(vl_corrigee),
                    "vraie": stats_risque(vl_vraie)}).round(4))
# Le filtre repère les 3 erreurs mais signale aussi une vingtaine de VL légitimes (faux positifs) :
# le seuil se règle sur l'historique,
# et toute correction doit être tracée (date, ancienne valeur, nouvelle valeur).
```

</details>

## Module 4 : Outliers dans un univers de fonds

**Contexte** : dans une base de référence de fonds, des erreurs de saisie courantes sont les unités mélangées (k€, M€, Md€), les décimales mal placées et les valeurs négatives. Une variable comme l'encours est très asymétrique : on travaille sur son logarithme.

```python
n = 60
classes = rng.choice(["Actions", "Obligations", "Diversifié"], n)
fonds = pd.DataFrame({
    "nom_fonds": [f"Fonds {i+1:02d}" for i in range(n)],
    "classe_actifs": classes,
    "encours_meur": np.round(rng.lognormal(6.5, 0.8, n), 1),       # médiane environ 665 M EUR
    "frais_pct": np.round(np.clip(rng.normal(1.0, 0.35, n), 0.1, None), 2),
    "perf_1a_pct": np.round(rng.normal(5, 4, n), 2),
})
# Erreurs injectées
fonds.loc[7, "encours_meur"] = 5_000_000      # unité erronée (k EUR au lieu de M EUR)
fonds.loc[21, "encours_meur"] = -200          # encours négatif
fonds.loc[33, "frais_pct"] = 15.0             # 1,5 % saisi 15 %
fonds.loc[45, "perf_1a_pct"] = 85.0           # performance suspecte (à valider avec le métier)
```

### Exercice 4.1 : visualiser

Tracez un diagramme en boîtes de `encours_meur` par classe d'actifs, en échelle logarithmique. Les points isolés sont-ils cohérents avec les erreurs injectées ?

<details><summary>Correction</summary>

```python
fonds[fonds["encours_meur"] > 0].boxplot(column="encours_meur", by="classe_actifs")  # log impossible pour valeurs <= 0
plt.yscale("log")
plt.suptitle("")
plt.title("Encours par classe d'actifs (échelle log, valeurs positives)")
plt.show()
# L'encours de 5 000 000 apparaît loin au-dessus des boîtes. L'encours négatif ne peut pas
# être affiché en log : il se détecte par une règle métier (encours <= 0).
```

</details>

### Exercice 4.2 : IQR par classe d'actifs

Écrivez une fonction `flag_iqr(s, k=1.5)` et appliquez-la avec `groupby(...).transform` aux colonnes `frais_pct` et `perf_1a_pct`, ainsi qu'au logarithme de l'encours (valeurs positives). Affichez les fonds signalés.

<details><summary>Correction</summary>

```python
def flag_iqr(s, k=1.5):
    """True pour les valeurs hors de [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)

fonds["log_encours"] = np.log(fonds["encours_meur"].where(fonds["encours_meur"] > 0))   # NaN si <= 0
for col in ["frais_pct", "perf_1a_pct", "log_encours"]:
    fonds["out_" + col] = fonds.groupby("classe_actifs")[col].transform(flag_iqr)

cols_out = [c for c in fonds.columns if c.startswith("out_")]
print(fonds.loc[fonds[cols_out].any(axis=1), ["nom_fonds", "classe_actifs", "encours_meur", "frais_pct", "perf_1a_pct"] + cols_out])
# La comparaison se fait au sein de chaque classe : 85 % de performance est suspect pour des obligations,
# moins pour des actions. Quelques fonds légitimes peuvent aussi être signalés (faux positifs).
```

</details>

### Exercice 4.3 : règles métier et décision

1. Ajoutez des règles métier : `encours_meur <= 0`, `frais_pct > 5`, `abs(perf_1a_pct) > 50`.
2. Créez une colonne `statut` : « Erreur » (règle métier violée), « À vérifier » (outlier statistique seul), « OK ».
3. Dénombrez les statuts.

<details><summary>Correction</summary>

```python
regle_metier = (fonds["encours_meur"] <= 0) | (fonds["frais_pct"] > 5) | (fonds["perf_1a_pct"].abs() > 50)
stat = fonds[cols_out].any(axis=1)

fonds["statut"] = np.select([regle_metier, stat], ["Erreur", "À vérifier"], default="OK")
print(fonds["statut"].value_counts())
print(fonds[fonds["statut"] == "Erreur"][["nom_fonds", "encours_meur", "frais_pct", "perf_1a_pct"]])
# np.select applique les conditions dans l'ordre : "Erreur" prime sur "À vérifier".
# Le statut "Erreur" désigne une donnée à corriger à la source ; "À vérifier" nécessite un avis humain.
# Remarque : l'encours de 5 000 000 M EUR (5 000 Md EUR) n'est pas attrapé par ces règles métier,
# seul le test statistique le signale. Ajoutez une borne haute si besoin.
```

</details>

## Module 5 : Mini-projet, rapport de qualité de données

**Contexte** : avant chaque comité, l'équipe doit contrôler automatiquement les données de l'univers de fonds.

**Livrable** : une fonction `controle_qualite(df, colonnes, seuil=3.5)` qui renvoie un DataFrame des anomalies avec : index du fonds, nom, colonne, valeur, score robuste (MAD) et classe d'actifs. La détection se fait par classe d'actifs. Puis : export CSV, graphique de synthèse (nombre d'anomalies par colonne) et 3 lignes de commentaire.

**Grille** : fonction réutilisable /6, détection par groupe /4, export /2, graphique /3, commentaire /3, lisibilité /2.

### Mini-projet

Écrivez `controle_qualite`, appliquez-la à `fonds` pour `frais_pct`, `perf_1a_pct` et `log_encours`, exportez `rapport_qualite.csv` et tracez le graphique.

<details><summary>Correction</summary>

```python
def controle_qualite(df, colonnes, seuil=3.5, groupe="classe_actifs"):
    """Renvoie les anomalies par score robuste MAD, calculé au sein de chaque groupe."""
    lignes = []
    for col in colonnes:
        for nom_groupe, sous in df.groupby(groupe):
            s = sous[col].dropna()
            mad = stats.median_abs_deviation(s, scale="normal")
            if mad == 0:                                  # série constante : rien à signaler
                continue
            score = (s - s.median()) / mad
            for idx in score.index[score.abs() > seuil]:
                lignes.append({"index": idx, "nom_fonds": df.loc[idx, "nom_fonds"],
                               groupe: nom_groupe, "colonne": col,
                               "valeur": df.loc[idx, col], "score_robuste": round(score[idx], 2)})
    return pd.DataFrame(lignes)

rapport = controle_qualite(fonds, ["frais_pct", "perf_1a_pct", "log_encours"])
rapport.to_csv("rapport_qualite.csv", index=False)
print(rapport)

rapport["colonne"].value_counts().plot(kind="bar", title="Anomalies détectées par colonne")
plt.ylabel("Nombre d'anomalies")
plt.tight_layout()
plt.show()
# Commentaire : le score robuste par classe d'actifs repère les erreurs d'unité et de décimale
# sans être masqué par elles. Les cas signalés sont à valider avec le métier avant correction.
# La liste complète est conservée dans rapport_qualite.csv pour la traçabilité.
```

</details>

## Module 6 : QCM de validation

1. Pourquoi la médiane est-elle plus robuste que la moyenne ? a) elle est plus rapide à calculer b) elle dépend de l'ordre des valeurs et non de leur amplitude c) elle ignore les doublons d) elle suppose une loi normale
2. Quelle limite a la règle « médiane ± 2σ » avec un outlier géant ? a) σ est gonflé par l'outlier, ce qui masque les autres anomalies b) elle supprime trop peu de valeurs normales c) elle ne fonctionne qu'avec des entiers d) aucune
3. Un outlier selon l'IQR est hors de : a) [Q1 − IQR ; Q3 + IQR] b) [Q1 − 1,5·IQR ; Q3 + 1,5·IQR] c) [min ; max] d) [médiane ± σ]
4. Le MAD normalisé (`scale="normal"`) est comparable à : a) la variance b) un écart-type pour une loi normale c) le mode d) l'IQR
5. Une VL multipliée par 10 par erreur donne : a) un rendement de +900 % suivi de −90 % b) un rendement de +10 % c) un rendement nul d) un rendement négatif le jour même
6. Distinguer une erreur d'un krach réel repose notamment sur : a) le signe du rendement b) le retour à la normale le lendemain (aller-retour) c) la taille de l'échantillon d) la classe d'actifs
7. Winsoriser consiste à : a) supprimer les extrêmes b) ramener les extrêmes aux percentiles choisis c) remplacer par la moyenne d) trier la série
8. Pourquoi détecter par classe d'actifs ? a) pour accélérer le code b) car une valeur normale pour une classe peut être aberrante pour une autre c) car pandas l'impose d) pour supprimer les doublons

<details><summary>Correction</summary>
**Corrigé** : 1-b, 2-a, 3-b, 4-b, 5-a, 6-b, 7-b, 8-b.
</details>

## Bonnes pratiques

- Visualiser avant de supprimer : histogramme, boîte à moustaches, échelle logarithmique.
- Utiliser des statistiques robustes (médiane, MAD, IQR) plutôt que moyenne et écart-type pour détecter.
- Transformer les variables asymétriques (logarithme) avant de détecter.
- Combiner règles métier et tests statistiques.
- Ne jamais supprimer silencieusement : tracer ce qui est détecté, corrigé et pourquoi.
- Un outlier n'est pas toujours une erreur : un vrai événement de marché doit être conservé.

## Extensions possibles

- `IsolationForest` et `LocalOutlierFactor` (scikit-learn) pour des anomalies multivariées.
- Détection d'anomalies sur des flux de collecte et sur des écarts de suivi.
- Contrôles de qualité automatisés dans un pipeline de données (tests, alertes).
- Estimation robuste de la volatilité (EWMA, estimateurs robustes).
