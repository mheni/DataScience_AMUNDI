# Atelier 3 : Séries temporelles de valeurs liquidatives en gestion d'actifs

**Public** : gérants d'actifs, analystes, risk managers (niveau débutant à intermédiaire en Python)
**Durée** : 1 journée (environ 6 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections
**Prérequis** : Atelier 1 (pandas, matplotlib) et Atelier 2 (lois de probabilité, VaR)

**Contexte fil rouge** : vous suivez trois fonds d'un gérant d'actifs européen (actions, diversifié, monétaire) face à un indice de référence. À partir de leurs valeurs liquidatives (VL) quotidiennes, vous calculez rendements, volatilité, drawdown, VaR et indicateurs relatifs à l'indice, puis vous produisez une fiche risque/performance.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les conventions de calcul (252 jours, taux sans risque de 2 %) sont pédagogiques.

## Objectifs pédagogiques

1. Charger une série temporelle avec un index de dates (`parse_dates`, `index_col`) et la nettoyer (valeurs manquantes, `ffill`).
2. Sélectionner des périodes par date (`loc['2025-03':'2025-06']`).
3. Calculer rendements simples et logarithmiques (`pct_change`, `np.log`) et performance cumulée.
4. Utiliser des fenêtres glissantes (`rolling`) : volatilité, moyennes mobiles, corrélation.
5. Rééchantillonner (`resample`) en mensuel et calculer la performance par année civile.
6. Mesurer le risque : drawdown, VaR historique, asymétrie et kurtosis.
7. Comparer à un indice : beta, tracking error, ratio d'information.
8. Produire une fiche risque/performance exportable.

## Fil rouge avec les ateliers précédents

| Atelier | Notion | Reprise en séries temporelles |
|---|---|---|
| 1 | `read_csv`, `groupby`, `merge`, `datetime` | index de dates, `resample` |
| 1 | `apply`, `lambda` | rendement cumulé sur une période avec `resample().apply` |
| 2 | loi normale, VaR à 95 % | VaR historique vs VaR normale |
| 2 | simulation de Monte-Carlo | génération des VL simulées |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place et génération des VL | 20 min |
| 1 | Index de dates, nettoyage, sélection par période | 50 min |
| 2 | Rendements et performance cumulée | 50 min |
| 3 | Fenêtres glissantes | 60 min |
| 4 | Rééchantillonnage et performance calendaire | 40 min |
| 5 | Risque : drawdown et VaR | 60 min |
| 6 | Comparaison à l'indice | 50 min |
| 7 | Mini-projet : fiche risque/performance | 40 min |
| 8 | QCM et bilan | 20 min |

## Module 0 : Mise en place

**Explication** : on simule des rendements quotidiens corrélés à un indice. Les VL sont ensuite obtenues par cumul des rendements (base 100). Quelques valeurs manquantes sont insérées volontairement. `pd.bdate_range` génère les jours ouvrés.

```python
import numpy as np                   # calcul numérique
import pandas as pd                  # séries temporelles
import matplotlib.pyplot as plt      # graphiques
from scipy import stats              # loi normale (VaR paramétrique)

rng = np.random.default_rng(42)      # graine : résultats reproductibles
```

```python
# Jours ouvrés du 02/01/2023 au 30/11/2026
dates = pd.bdate_range("2023-01-02", "2026-11-30")
T = len(dates)

# Rendements quotidiens de l'indice de référence (avec une période de stress)
r_idx = rng.normal(0.0003, 0.011, T)
r_idx[300:340] += rng.normal(-0.004, 0.010, 40)          # 40 jours de marché dégradé

# Rendements des fonds : sensibilité (beta) à l'indice + bruit propre au fonds
r_act = 1.05 * r_idx + rng.normal(0.0001, 0.002, T)       # fonds actions
r_div = 0.50 * r_idx + rng.normal(0.00005, 0.0015, T)     # fonds diversifié
r_mon = 0.00008 + rng.normal(0, 0.00003, T)               # fonds monétaire (quasi sans risque)

# Valeurs liquidatives en base 100 : cumul des rendements
vl = pd.DataFrame({
    "indice_europe":    100 * np.cumprod(1 + r_idx),
    "fonds_actions":    100 * np.cumprod(1 + r_act),
    "fonds_diversifie": 100 * np.cumprod(1 + r_div),
    "fonds_monetaire":  100 * np.cumprod(1 + r_mon),
}, index=dates).round(4)
vl.index.name = "date"

# Trois valeurs manquantes volontaires (VL non publiée)
vl.iloc[[10, 200, 500], 1] = np.nan

vl.to_csv("vl.csv")                  # sauvegarde, comme un export de base de VL
print(vl.shape)
```

## Module 1 : Index de dates, nettoyage, sélection par période

**Explication** : un index de type `DatetimeIndex` permet de sélectionner des périodes avec des chaînes de dates (`'2025'`, `'2025-03'`). Une VL manquante se remplace par la dernière VL connue avec `ffill()`.

### Exercice 1.1 : chargement

1. Chargez `vl.csv` dans `vl` avec la colonne `date` en index de dates.
2. Affichez `head()`, `tail()`, `shape` et `info()`.
3. Comptez les valeurs manquantes par colonne.

<details><summary>Correction</summary>

```python
# index_col + parse_dates : la colonne date devient un DatetimeIndex
vl = pd.read_csv("vl.csv", index_col="date", parse_dates=True)
print(vl.head())
print(vl.tail())
print(vl.shape)
vl.info()
print(vl.isna().sum())        # 3 VL manquantes sur fonds_actions
```

</details>

### Exercice 1.2 : nettoyage

1. Repérez les dates des VL manquantes.
2. Remplacez-les par la dernière VL connue (`ffill`).
3. Vérifiez qu'il n'en reste aucune.

<details><summary>Correction</summary>

```python
print(vl[vl["fonds_actions"].isna()].index.tolist())   # dates concernées
vl = vl.ffill()                                        # report de la dernière VL connue
print(vl.isna().sum().sum())                           # 0
# Justification : une VL absente un jour ouvré = la valeur de la veille
# (alternative : interpolate() pour une interpolation linéaire)
```

</details>

### Exercice 1.3 : sélection par période

1. Extrayez toute l'année 2025.
2. Extrayez de mars à juin 2025 pour `fonds_actions` et `indice_europe`.
3. Quelles sont la VL de début et de fin de la période 2025 pour `fonds_actions` ?

<details><summary>Correction</summary>

```python
vl_2025 = vl.loc["2025"]                                         # année entière
periode = vl.loc["2025-03":"2025-06", ["fonds_actions", "indice_europe"]]   # borne de fin incluse
print(periode.head())
print(vl_2025["fonds_actions"].iloc[0], vl_2025["fonds_actions"].iloc[-1])
vl_2025[["fonds_actions", "indice_europe"]].plot(title="VL 2025 (base 100 à l'origine)")
plt.show()
```

</details>

## Module 2 : Rendements et performance cumulée

**Rappels**
- Rendement simple : \(r_t = VL_t / VL_{t-1} - 1\) (`pct_change`).
- Rendement logarithmique : \(\ln(VL_t / VL_{t-1})\), additif dans le temps.
- Performance cumulée : \(\prod (1+r_t) - 1\).

### Exercice 2.1 : rendements quotidiens

1. Calculez les rendements simples (`ret`) avec `pct_change` en supprimant la première ligne vide.
2. Calculez les rendements logarithmiques (`ret_log`).
3. Vérifiez que, pour de petits rendements, les deux sont proches.

<details><summary>Correction</summary>

```python
ret = vl.pct_change().dropna()                 # rendement simple ; 1re ligne = NaN, supprimée
ret_log = np.log(vl / vl.shift(1)).dropna()    # rendement logarithmique

print(ret.describe().round(4))
print("Écart absolu max :", (ret - ret_log).abs().max().round(5).to_dict())
```

</details>

### Exercice 2.2 : performance cumulée

1. Calculez la performance cumulée de chaque série depuis l'origine.
2. Tracez les 4 courbes.
3. Quel fonds a le mieux performé sur la période ?

<details><summary>Correction</summary>

```python
perf = (1 + ret).cumprod() - 1                 # (1+r1)(1+r2)... - 1
perf.plot(title="Performance cumulée depuis le 02/01/2023")
plt.ylabel("Performance")
plt.show()
print((perf.iloc[-1] * 100).round(2))          # performance totale en %
print("Meilleure performance :", perf.iloc[-1].idxmax())
```

</details>

### Exercice 2.3 : jours extrêmes

Avec `apply`/`lambda` ou des filtres, identifiez pour `fonds_actions` : le meilleur jour, le pire jour et le nombre de jours à plus de -2 % de baisse.

<details><summary>Correction</summary>

```python
s = ret["fonds_actions"]
print("Meilleur jour :", s.idxmax().date(), round(s.max(), 4))
print("Pire jour     :", s.idxmin().date(), round(s.min(), 4))
print("Jours < -2 %  :", int((s < -0.02).sum()))      # un booléen se somme comme 0/1
```

</details>

## Module 3 : Fenêtres glissantes

**Explication** : `rolling(n)` calcule une statistique sur les n dernières observations. Volatilité annualisée = écart-type quotidien \(\times \sqrt{252}\).

### Exercice 3.1 : volatilité glissante

1. Calculez la volatilité annualisée sur 21 jours (≈ 1 mois) pour chaque série.
2. Tracez-la pour `fonds_actions` et `fonds_diversifie`.
3. À quelle période la volatilité de `fonds_actions` est-elle la plus élevée ?

<details><summary>Correction</summary>

```python
vol21 = ret.rolling(21).std() * np.sqrt(252)     # écart-type sur 21 jours, annualisé
vol21[["fonds_actions", "fonds_diversifie"]].plot(title="Volatilité annualisée glissante (21 jours)")
plt.show()
print("Pic de volatilité :", vol21["fonds_actions"].idxmax().date(),
      round(vol21["fonds_actions"].max(), 3))
# Le pic (mars 2024) correspond à la période de stress injectée dans la simulation.
```

</details>

### Exercice 3.2 : moyennes mobiles et croisements

Pour `fonds_actions` :

1. Calculez les moyennes mobiles à 50 et 200 jours de la VL.
2. Tracez la VL et les deux moyennes.
3. Comptez le nombre de croisements de la moyenne 50 jours au-dessus ou en dessous de la moyenne 200 jours.

<details><summary>Correction</summary>

```python
v = vl["fonds_actions"]
ma50 = v.rolling(50).mean()
ma200 = v.rolling(200).mean()

pd.DataFrame({"VL": v, "MM50": ma50, "MM200": ma200}).plot(title="Fonds actions : moyennes mobiles")
plt.show()

signal = (ma50 > ma200)                                     # True si MM50 au-dessus de MM200
valide = ma200.notna()                                      # on ignore les 199 premiers jours
croisements = signal[valide].astype(int).diff().abs().sum() # chaque changement d'état = 1 croisement
print("Nombre de croisements :", int(croisements))
```

</details>

### Exercice 3.3 : corrélation glissante

Calculez et tracez la corrélation glissante sur 63 jours (≈ 3 mois) entre `fonds_actions` et `indice_europe`, puis entre `fonds_diversifie` et `indice_europe`.

<details><summary>Correction</summary>

```python
corr63 = pd.DataFrame({
    "actions_vs_indice":    ret["fonds_actions"].rolling(63).corr(ret["indice_europe"]),
    "diversifie_vs_indice": ret["fonds_diversifie"].rolling(63).corr(ret["indice_europe"]),
})
corr63.plot(title="Corrélation glissante à 63 jours")
plt.show()
print(corr63.mean().round(3))
```

</details>

## Module 4 : Rééchantillonnage et performance calendaire

**Explication** : `resample` regroupe les observations par période (mois, trimestre, année), comme `groupby` mais sur le temps. Fin de mois : `"ME"` (pandas 2.2 et plus ; sinon `"M"`).

### Exercice 4.1 : performance mensuelle

1. Calculez la performance mensuelle de chaque série avec `(1 + ret).resample("ME").prod() - 1`.
2. Identifiez le pire mois du `fonds_actions`.
3. Tracez les performances mensuelles du `fonds_actions` en barres.

<details><summary>Correction</summary>

```python
perf_mensuelle = (1 + ret).resample("ME").prod() - 1     # composition des rendements du mois
print(perf_mensuelle.tail().round(4))
print("Pire mois :", perf_mensuelle["fonds_actions"].idxmin().strftime("%Y-%m"),
      round(perf_mensuelle["fonds_actions"].min(), 4))

perf_mensuelle["fonds_actions"].plot(kind="bar", figsize=(12, 4), title="Performance mensuelle du fonds actions")
plt.xticks(range(0, len(perf_mensuelle), 6),
           perf_mensuelle.index.strftime("%Y-%m")[::6], rotation=45)
plt.show()
```

</details>

### Exercice 4.2 : performance par année civile

Calculez la performance par année civile de chaque série. Que représente la dernière ligne (2026) ?

<details><summary>Correction</summary>

```python
perf_annuelle = (1 + ret).groupby(ret.index.year).prod() - 1
print((perf_annuelle * 100).round(2))
# 2026 est une année partielle : performance depuis le début de l'année (YTD) au 30/11/2026.
```

</details>

### Exercice 4.3 : VL de fin de mois

Extrayez la dernière VL de chaque mois avec `resample("ME").last()`, puis recalculez la performance mensuelle avec `pct_change`. Comparez avec l'exercice 4.1.

<details><summary>Correction</summary>

```python
vl_mensuelle = vl.resample("ME").last()                  # dernière VL du mois
perf_m2 = vl_mensuelle.pct_change().dropna()
# Premier mois : l'exercice 4.1 inclut janvier 2023 en entier, ici il manque (pas de VL du mois précédent)
comparaison = (perf_mensuelle.iloc[1:] - perf_m2).abs().max()
print(comparaison.round(6))   # proche de 0 : les deux méthodes sont équivalentes
```

</details>

## Module 5 : Risque, drawdown et VaR

**Rappels**
- Drawdown : \(VL_t / \max_{s\le t} VL_s - 1\). Le maximum drawdown est son minimum.
- VaR historique à 95 % : quantile à 5 % des rendements.
- Rendements financiers : queues souvent plus épaisses que la loi normale (kurtosis supérieur à 0).

### Exercice 5.1 : drawdown

1. Calculez le drawdown de chaque série avec `cummax`.
2. Donnez le maximum drawdown et sa date pour chaque série.
3. Tracez le drawdown de `fonds_actions` et `indice_europe`.

<details><summary>Correction</summary>

```python
drawdown = vl / vl.cummax() - 1                    # écart au plus haut historique
mdd = drawdown.min()                               # pire baisse depuis un sommet
date_mdd = drawdown.idxmin()                       # date du creux
print(pd.DataFrame({"max_drawdown": mdd.round(4), "date": date_mdd.dt.date}))

drawdown[["fonds_actions", "indice_europe"]].plot(title="Drawdown")
plt.fill_between(drawdown.index, drawdown["fonds_actions"], 0, alpha=0.2)
plt.show()
```

</details>

### Exercice 5.2 : VaR historique et VaR normale

Pour `fonds_actions` et `fonds_diversifie` :

1. Calculez la VaR historique à 95 % sur 1 jour.
2. Calculez la VaR paramétrique (loi normale de même moyenne et écart-type).
3. Comparez et commentez.

<details><summary>Correction</summary>

```python
res = {}
for nom in ["fonds_actions", "fonds_diversifie"]:
    s = ret[nom]
    var_hist = s.quantile(0.05)                                   # quantile empirique à 5 %
    var_norm = stats.norm.ppf(0.05, s.mean(), s.std())            # hypothèse normale (atelier 2)
    res[nom] = {"VaR_hist_95": var_hist, "VaR_normale_95": var_norm}
print(pd.DataFrame(res).T.round(4))
# Interprétation : dans 95 % des jours, la perte ne dépasse pas la VaR (en valeur absolue).
# Un écart entre les deux méthodes signale un écart à la normalité.
```

</details>

### Exercice 5.3 : forme de la distribution

Calculez l'asymétrie (`skew`) et l'aplatissement (`kurt`) des rendements, et tracez l'histogramme de `fonds_actions` avec la densité normale.

<details><summary>Correction</summary>

```python
print(pd.DataFrame({"skew": ret.skew(), "kurtosis": ret.kurt()}).round(3))

s = ret["fonds_actions"]
x = np.linspace(s.min(), s.max(), 300)
plt.hist(s, bins=60, density=True, alpha=0.6, label="Rendements")
plt.plot(x, stats.norm.pdf(x, s.mean(), s.std()), "r", label="Normale")
plt.title("Rendements quotidiens du fonds actions")
plt.legend()
plt.show()
# La période de stress injectée épaissit légèrement les queues : kurtosis un peu supérieure à 0.
```

</details>

## Module 6 : Comparaison à l'indice

**Rappels** (avec rendements quotidiens, 252 jours par an)
- Rendement actif : \(r_{fonds} - r_{indice}\). Tracking error = écart-type du rendement actif \(\times\sqrt{252}\).
- Beta = covariance(fonds, indice) / variance(indice).
- Ratio d'information = (rendement annualisé fonds - indice) / tracking error.

### Exercice 6.1 : indicateurs relatifs

Pour chaque fonds, calculez la corrélation avec l'indice, le beta, la tracking error annualisée et le ratio d'information.

<details><summary>Correction</summary>

```python
fonds = ["fonds_actions", "fonds_diversifie", "fonds_monetaire"]
n_jours = len(ret)

def rendement_annualise(s):
    """Rendement annualisé géométrique d'une série de rendements quotidiens."""
    return (1 + s).prod() ** (252 / len(s)) - 1

rend_idx = rendement_annualise(ret["indice_europe"])
lignes = {}
for f in fonds:
    actif = ret[f] - ret["indice_europe"]                         # rendement actif quotidien
    te = actif.std() * np.sqrt(252)                               # tracking error annualisée
    beta = ret[f].cov(ret["indice_europe"]) / ret["indice_europe"].var()
    info = (rendement_annualise(ret[f]) - rend_idx) / te
    lignes[f] = {"correlation": ret[f].corr(ret["indice_europe"]),
                 "beta": beta, "tracking_error": te, "ratio_information": info}
print(pd.DataFrame(lignes).T.round(3))
# Le beta du fonds actions est proche de 1,05 et celui du diversifié proche de 0,50 (valeurs de la simulation).
```

</details>

### Exercice 6.2 : nuage de rendements

Tracez un nuage de points des rendements quotidiens de `fonds_actions` (y) en fonction de l'indice (x), avec la droite de régression (`np.polyfit`). Que représente la pente ?

<details><summary>Correction</summary>

```python
x = ret["indice_europe"]
y = ret["fonds_actions"]
pente, ordonnee = np.polyfit(x, y, 1)               # régression linéaire y = pente * x + ordonnee

plt.scatter(x, y, s=5, alpha=0.4)
plt.plot(x, pente * x + ordonnee, "r", label=f"pente (beta) = {pente:.2f}")
plt.xlabel("Rendement indice")
plt.ylabel("Rendement fonds actions")
plt.legend()
plt.show()
# La pente est le beta : sensibilité du fonds aux mouvements de l'indice.
# L'ordonnée à l'origine (quotidienne) approxime l'alpha.
```

</details>

## Module 7 : Mini-projet, fiche risque/performance

**Contexte** : votre responsable demande une fiche mensuelle pour le comité de suivi des fonds.

**Livrable** : un tableau `fiche` avec, pour chaque fonds : performance annualisée, volatilité annualisée, maximum drawdown, VaR historique 95 % à 1 jour, ratio de Sharpe (taux sans risque 2 %), beta et tracking error vs indice. Puis un graphique à deux panneaux (performance cumulée + drawdown), un export CSV et 3 lignes de commentaire.

**Grille** : calculs corrects /8, graphique lisible /4, export /2, commentaire /4, lisibilité du code /2.

### Mini-projet

Construisez `fiche`, exportez `fiche_risque_performance.csv` et tracez le graphique.

<details><summary>Correction</summary>

```python
rf = 0.02                                                   # taux sans risque annuel
lignes = {}
for f in ["indice_europe", "fonds_actions", "fonds_diversifie", "fonds_monetaire"]:
    s = ret[f]
    perf_ann = (1 + s).prod() ** (252 / len(s)) - 1         # rendement annualisé
    vol_ann = s.std() * np.sqrt(252)                        # volatilité annualisée
    lignes[f] = {
        "perf_annualisee": perf_ann,
        "volatilite": vol_ann,
        "max_drawdown": drawdown[f].min(),
        "VaR_95_1j": s.quantile(0.05),
        "sharpe": (perf_ann - rf) / vol_ann,
        "beta": s.cov(ret["indice_europe"]) / ret["indice_europe"].var(),
        "tracking_error": (s - ret["indice_europe"]).std() * np.sqrt(252),
    }
fiche = pd.DataFrame(lignes).T.round(4)
fiche.to_csv("fiche_risque_performance.csv")
print(fiche)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
perf.plot(ax=ax1, title="Performance cumulée")
drawdown.plot(ax=ax2, title="Drawdown", legend=False)
plt.tight_layout()
plt.show()
# Commentaire : le fonds actions suit l'indice (beta proche de 1,05) mais amplifie son drawdown (environ -43 % contre -36 %).
# Le diversifié réduit volatilité et drawdown. Le monétaire est quasi sans risque : son Sharpe,
# calculé avec une volatilité minuscule, est peu significatif.
```

</details>

## Module 8 : QCM de validation

1. `vl.pct_change()` calcule : a) la VL moyenne b) \(VL_t/VL_{t-1}-1\) c) la différence absolue d) le log de la VL
2. Pour annualiser une volatilité quotidienne : a) × 252 b) × \(\sqrt{252}\) c) ÷ 252 d) × 12
3. `vl.loc["2025-03":"2025-06"]` : a) exclut juin b) inclut juin c) renvoie une erreur d) sélectionne par position
4. `ffill()` : a) supprime les NaN b) remplace par la dernière valeur connue c) remplace par la moyenne d) trie la série
5. Le maximum drawdown est : a) la plus forte hausse b) la pire baisse depuis un sommet c) l'écart-type d) le quantile à 5 %
6. `(1 + ret).resample("ME").prod() - 1` donne : a) la moyenne mensuelle b) la performance mensuelle composée c) la volatilité mensuelle d) la VaR mensuelle
7. Le beta d'un fonds vs indice vaut : a) corrélation/volatilité b) cov(fonds, indice)/var(indice) c) tracking error d) pente de la VL
8. Une kurtosis supérieure à 0 indique : a) des queues plus épaisses que la normale b) une distribution plate c) l'absence de risque d) une asymétrie positive

<details><summary>Correction</summary>
**Corrigé** : 1-b, 2-b, 3-b, 4-b, 5-b, 6-b, 7-b, 8-a.
</details>

## Bonnes pratiques

- Vérifier que l'index est bien un `DatetimeIndex`, trié et sans doublon.
- Traiter les valeurs manquantes avant de calculer des rendements.
- Ne pas mélanger rendements simples (composés par produit) et logarithmiques (additifs).
- Documenter les conventions : 252 jours, taux sans risque, niveau de confiance de la VaR.
- Avec des données réelles, vérifier la période et la devise des VL, ainsi que les distributions de dividendes.

## Extensions possibles

- Décomposition tendance/saisonnalité (`statsmodels.tsa.seasonal_decompose`).
- Autocorrélation (`pandas.plotting.autocorrelation_plot`) et tests de stationnarité (ADF).
- Modèles ARIMA, GARCH pour la volatilité.
- Backtest d'une stratégie de croisement de moyennes mobiles avec coûts de transaction.
- Prévision de flux ou de VL avec scikit-learn.
