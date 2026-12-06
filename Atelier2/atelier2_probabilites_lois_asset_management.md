# Atelier 2 : Probabilités conditionnelles et lois de probabilité appliquées à la gestion d'actifs

**Public** : gérants d'actifs, analystes, risk managers (niveau débutant à intermédiaire en Python)
**Durée** : 1/2 journée à 1 journée (environ 5 h)
**Format** : notebook Jupyter / Google Colab, exercices guidés + corrections
**Prérequis** : Atelier 1 (Python, pandas, matplotlib)

**Contexte fil rouge** : vous travaillez dans une équipe de gestion d'un gérant d'actifs européen. Vous devez (1) comprendre le comportement de souscription des investisseurs selon leur profil, (2) modéliser des rendements, des délais entre ordres et des volumes d'ordres avec des lois de probabilité, (3) estimer un risque de liquidité (rachats).

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. Les paramètres (probabilités, moyennes, seuils) sont pédagogiques et ne constituent pas une méthodologie de production.

## Objectifs pédagogiques

1. Distinguer \(P(E)\), \(P(F)\), \(P(E|F)\) et \(P(E,F)\) sur des données simulées.
2. Vérifier l'indépendance de deux événements et la formule de Bayes en Python.
3. Générer des échantillons avec NumPy et tracer des densités théoriques avec `scipy.stats`.
4. Comparer histogramme empirique et distribution théorique (uniforme, normale, exponentielle, binomiale, Poisson).
5. Relier chaque loi à un phénomène de gestion d'actifs (rendements, délais, nombre d'ordres, mois gagnants).
6. Estimer une probabilité de risque (VaR paramétrique, rachats massifs) par formule et par simulation de Monte-Carlo.

## Correspondance avec les ateliers sources

| Source | Notion d'origine | Transposition gestion d'actifs |
|---|---|---|
| Atelier 3 | population de 100 000 personnes par tranche d'âge | 100 000 investisseurs par tranche d'âge |
| Atelier 3 | achat ou non | souscription à un fonds ou non |
| Atelier 3 | P(E\|F), P(F), P(E), P(E,F) | probabilité de souscrire sachant la tranche d'âge |
| Atelier 3 | cas indépendant (0,45), formule de Bayes | segmentation sans effet, retrouver P(âge \| souscripteur) |
| Atelier 4 | loi uniforme | chocs aléatoires équiprobables |
| Atelier 4 | loi normale | rendements annuels d'un fonds, VaR |
| Atelier 4 | loi exponentielle | temps d'attente entre deux ordres |
| Atelier 4 | loi binomiale (n=10, p=0,5) | nombre de mois gagnants sur 10 mois |
| Atelier 4 | loi de Poisson (μ=500) | nombre d'ordres reçus dans la journée |

## Déroulé

| Module | Contenu | Durée |
|---|---|---|
| 0 | Mise en place | 10 min |
| 1 | Probabilité conditionnelle : comportement de souscription | 90 min |
| 2 | Lois de probabilité et visualisation | 120 min |
| 3 | Mini-projet : risque de liquidité (rachats) | 50 min |
| 4 | QCM et bilan | 20 min |

## Module 0 : Mise en place

**Explication** : on fixe une graine aléatoire pour que tous les participants obtiennent les mêmes résultats. `scipy.stats` fournit les lois de probabilité : `pdf` (densité), `pmf` (masse), `cdf` (probabilité cumulée), `sf` (probabilité de dépasser un seuil), `ppf` (quantile).

```python
import numpy as np                   # tirages aléatoires et calcul numérique
import pandas as pd                  # tableaux
import matplotlib.pyplot as plt      # graphiques
from scipy import stats              # lois de probabilité (norm, expon, binom, poisson...)

rng = np.random.default_rng(42)      # générateur reproductible
```

## Module 1 : Probabilité conditionnelle (atelier 3)

**Contexte** : on simule 100 000 investisseurs répartis par tranche d'âge (20, 30, 40, 50, 60, 70 ans). Chacun souscrit ou non à un fonds.

**Rappels**
- \(E\) : l'investisseur souscrit. \(F\) : l'investisseur a 30 ans.
- \(P(E|F) = P(E,F) / P(F)\).
- \(E\) et \(F\) sont indépendants si \(P(E|F) = P(E)\), soit \(P(E,F) = P(E)\,P(F)\).
- Bayes : \(P(F|E) = P(E|F)\,P(F) / P(E)\).

### Exercice 1.1 : simulation dépendante

La probabilité de souscrire dépend de l'âge : 0,2 pour les 20 ans, 0,3 pour les 30 ans, puis 0,4, 0,5, 0,6 et 0,7.

1. Simulez 100 000 investisseurs (`ages`) et leur décision (`achat`, booléen).
2. Calculez \(P(F)\), \(P(E)\), \(P(E,F)\) et \(P(E|F)\) avec F = « a 30 ans ».
3. Comparez \(P(E|F)\) et \(P(E)\). E et F sont-ils indépendants ?

<details><summary>Correction</summary>

```python
N = 100_000
tranches = [20, 30, 40, 50, 60, 70]
proba_souscription = {20: 0.2, 30: 0.3, 40: 0.4, 50: 0.5, 60: 0.6, 70: 0.7}

# 1) âge tiré au hasard, puis décision de souscrire selon la probabilité propre à l'âge
ages = rng.choice(tranches, N)
p_age = pd.Series(ages).map(proba_souscription).to_numpy()   # probabilité associée à chaque investisseur
achat = rng.random(N) < p_age                                # True si le tirage est sous la probabilité

# 2) événements : tableaux booléens
E = achat            # E : souscrit
F = (ages == 30)     # F : a 30 ans

P_F = F.mean()                 # part des 30 ans
P_E = E.mean()                 # taux global de souscription
P_EF = (E & F).mean()          # a 30 ans ET souscrit
P_E_sachant_F = P_EF / P_F     # définition de la probabilité conditionnelle

print(f"P(F)   = {P_F:.4f}")
print(f"P(E)   = {P_E:.4f}   (théorique : 0.45)")
print(f"P(E,F) = {P_EF:.4f}")
print(f"P(E|F) = {P_E_sachant_F:.4f}   (théorique : 0.30)")

# 3) comparaison : P(E|F) est très différent de P(E) -> dépendance
print("Indépendants ?", np.isclose(P_E_sachant_F, P_E, atol=0.01))
```

</details>

### Exercice 1.2 : visualiser la dépendance

Calculez le taux de souscription par tranche d'âge et tracez-le avec une ligne horizontale pour \(P(E)\).

<details><summary>Correction</summary>

```python
taux_par_age = pd.Series(achat).groupby(ages).mean()   # P(E | âge) pour chaque tranche
print(taux_par_age.round(3))

taux_par_age.plot(kind="bar", title="Taux de souscription par tranche d'âge")
plt.axhline(P_E, color="red", linestyle="--", label=f"P(E) = {P_E:.2f}")   # niveau global
plt.xlabel("Tranche d'âge")
plt.ylabel("P(souscription | âge)")
plt.legend()
plt.show()
```

</details>

### Exercice 1.3 : simulation indépendante

Refaites la simulation avec une probabilité de souscription identique pour tous les âges (0,45). Recalculez \(P(E|F)\), \(P(E)\) et vérifiez que \(P(E|F) \approx P(E)\).

<details><summary>Correction</summary>

```python
# Même probabilité pour tous les âges : l'âge n'apporte aucune information
achat_ind = rng.random(N) < 0.45
E_ind = achat_ind

P_E_ind = E_ind.mean()
P_EF_ind = (E_ind & F).mean()
P_E_sachant_F_ind = P_EF_ind / P_F

print(f"P(E)   = {P_E_ind:.4f}")
print(f"P(E|F) = {P_E_sachant_F_ind:.4f}")
print("Indépendants ?", np.isclose(P_E_sachant_F_ind, P_E_ind, atol=0.01))
print("P(E,F) vs P(E)P(F) :", round(P_EF_ind, 4), round(P_E_ind * P_F, 4))
```

</details>

### Exercice 1.4 : formule de Bayes

Vérifiez numériquement \(P(F|E) = P(E|F)\,P(F)/P(E)\) pour le cas dépendant, puis pour le cas indépendant. Calculez aussi \(P(F|E)\) directement (part des 30 ans parmi les souscripteurs) pour comparer.

<details><summary>Correction</summary>

```python
def verifier_bayes(E, F):
    """Retourne P(F|E) par Bayes et par calcul direct."""
    P_F = F.mean()
    P_E = E.mean()
    P_E_sachant_F = (E & F).mean() / P_F
    bayes = P_E_sachant_F * P_F / P_E     # formule de Bayes
    direct = F[E].mean()                  # part des 30 ans parmi les souscripteurs
    return bayes, direct

for nom, E_cas in [("dépendant", E), ("indépendant", E_ind)]:
    b, d = verifier_bayes(E_cas, F)
    print(f"{nom:12s} Bayes = {b:.4f} | direct = {d:.4f} | égaux : {np.isclose(b, d)}")
# Cas indépendant : P(F|E) ~ P(F), la connaissance de la souscription n'apprend rien sur l'âge
```

</details>

### Exercice 1.5 : extension, rachats et régime de marché

Un jour est « stress » avec une probabilité de 0,2, sinon « calme ». La probabilité de rachat d'un investisseur est 0,35 en stress et 0,10 en calme.

1. Simulez 100 000 jours/investisseurs.
2. Calculez \(P(\text{rachat})\) globale (théorique : 0,2×0,35 + 0,8×0,10 = 0,15).
3. Par Bayes, calculez \(P(\text{stress}|\text{rachat})\). Que concluez-vous ?

<details><summary>Correction</summary>

```python
stress = rng.random(N) < 0.2                          # F : jour de stress
p_rachat = np.where(stress, 0.35, 0.10)               # probabilité selon le régime
rachat = rng.random(N) < p_rachat                     # E : rachat

P_rachat = rachat.mean()
P_stress = stress.mean()
P_rachat_sachant_stress = rachat[stress].mean()
P_stress_sachant_rachat = P_rachat_sachant_stress * P_stress / P_rachat   # Bayes

print(f"P(rachat) = {P_rachat:.4f} (théorique 0.15)")
print(f"P(stress | rachat) = {P_stress_sachant_rachat:.4f} (théorique {0.35*0.2/0.15:.4f})")
# Conclusion : les jours de stress ne font que 20 % des jours,
# mais près de la moitié des rachats viennent de ces jours.
```

</details>

## Module 2 : Lois de probabilité (atelier 4)

**Objectif** : générer des données avec NumPy, tracer l'histogramme empirique et superposer la courbe théorique de `scipy.stats`.

**Astuce** : `density=True` dans `plt.hist` normalise l'histogramme pour le comparer à une densité.

### Exercice 2.1 : loi uniforme (chocs équiprobables)

1. Générez 100 000 valeurs uniformes entre -10 et 10 (par exemple des chocs de taux en points de base pour un scénario de stress).
2. Tracez l'histogramme.
3. Expliquez pourquoi il est plat.

<details><summary>Correction</summary>

```python
chocs = rng.uniform(-10, 10, 100_000)     # tirages uniformes entre -10 et 10

plt.hist(chocs, bins=50, density=True, alpha=0.6, label="Simulation")
plt.hlines(1 / 20, -10, 10, colors="red", label="Densité théorique 1/20")   # 1/(b-a)
plt.title("Loi uniforme : chocs équiprobables")
plt.legend()
plt.show()
# Explication : toutes les valeurs de l'intervalle ont la même densité 1/(b-a),
# donc les barres ont toutes la même hauteur.
```

</details>

### Exercice 2.2 : loi normale (rendements annuels)

1. Générez 10 000 rendements annuels (en %) selon une loi normale de moyenne 5 et d'écart-type 2.
2. Tracez l'histogramme et superposez la densité théorique \(N(5,2)\).
3. Comparez aussi les valeurs **centrées réduites** \((x-5)/2\) avec la densité normale centrée réduite \(N(0,1)\).
4. Calculez la VaR à 95 % (le rendement en dessous duquel on tombe dans 5 % des cas), par simulation puis par formule.

<details><summary>Correction</summary>

```python
mu, sigma = 5, 2
rendements = rng.normal(mu, sigma, 10_000)

# 2) histogramme vs densité théorique N(5, 2)
x = np.linspace(rendements.min(), rendements.max(), 300)
plt.hist(rendements, bins=50, density=True, alpha=0.6, label="Simulation")
plt.plot(x, stats.norm.pdf(x, mu, sigma), "r", label="N(5, 2) théorique")
plt.title("Rendements annuels simulés (%)")
plt.legend()
plt.show()

# 3) standardisation : (x - mu) / sigma suit N(0, 1)
z = (rendements - mu) / sigma
xz = np.linspace(-4, 4, 300)
plt.hist(z, bins=50, density=True, alpha=0.6, label="Valeurs centrées réduites")
plt.plot(xz, stats.norm.pdf(xz), "r", label="N(0, 1)")
plt.legend()
plt.show()

# 4) VaR 95 % : quantile à 5 %
var_sim = np.percentile(rendements, 5)
var_theo = stats.norm.ppf(0.05, mu, sigma)
print(f"VaR 95% simulée = {var_sim:.2f} %, théorique = {var_theo:.2f} %")
```

</details>

### Exercice 2.3 : loi exponentielle (délai entre deux ordres)

1. Tracez la densité d'une loi exponentielle de paramètre \(\lambda = 1\) sur [0, 10] (délai en heures entre deux ordres de souscription).
2. Interprétez cette loi.
3. Calculez la probabilité d'attendre plus de 2 heures. Vérifiez par simulation.

<details><summary>Correction</summary>

```python
x = np.linspace(0, 10, 300)
plt.plot(x, stats.expon.pdf(x, scale=1), label="Exponentielle (lambda = 1)")  # scale = 1/lambda
plt.title("Délai entre deux ordres (heures)")
plt.xlabel("Heures")
plt.legend()
plt.show()

# Interprétation : temps d'attente entre deux événements indépendants (arrivée d'ordres, défauts...).
# Les petits délais sont les plus probables, les longs délais sont rares.

p_theo = stats.expon.sf(2, scale=1)                 # P(T > 2) = exp(-2)
delais = rng.exponential(scale=1, size=100_000)
print(f"P(T > 2h) théorique = {p_theo:.4f}, simulée = {(delais > 2).mean():.4f}")
```

</details>

### Exercice 2.4 : loi binomiale (mois gagnants)

Un fonds a une probabilité 0,5 d'avoir un mois positif. Sur \(n = 10\) mois :

1. Tracez la PMF.
2. Interprétez la valeur la plus probable.
3. Calculez la probabilité d'avoir au moins 7 mois gagnants.

<details><summary>Correction</summary>

```python
n, p = 10, 0.5
k = np.arange(0, n + 1)                    # nombre de mois gagnants possibles : 0 à 10

plt.bar(k, stats.binom.pmf(k, n, p))       # PMF : probabilité de chaque valeur exacte
plt.title("Nombre de mois gagnants sur 10 (p = 0,5)")
plt.xlabel("Mois gagnants")
plt.ylabel("Probabilité")
plt.show()

# La valeur la plus probable est 5 (= n x p) : sur 10 mois, 5 gagnants est le résultat le plus fréquent.
mode = k[np.argmax(stats.binom.pmf(k, n, p))]
print("Valeur la plus probable :", mode)
print("P(au moins 7 mois gagnants) =", round(stats.binom.sf(6, n, p), 4))   # sf(6) = P(X > 6) = P(X >= 7)
```

</details>

### Exercice 2.5 : loi de Poisson (ordres par jour)

Un fonds reçoit en moyenne 500 ordres par jour.

1. Tracez la PMF entre 400 et 600.
2. Expliquez le type de phénomène modélisé.
3. Calculez la probabilité de recevoir plus de 550 ordres un jour donné.

<details><summary>Correction</summary>

```python
mu_ordres = 500
x = np.arange(400, 601)

plt.bar(x, stats.poisson.pmf(x, mu_ordres), width=1.0)
plt.title("Nombre d'ordres reçus par jour (Poisson, moyenne 500)")
plt.xlabel("Ordres")
plt.ylabel("Probabilité")
plt.show()

# Phénomène : nombre d'événements indépendants dans un intervalle de temps fixé
# (ordres dans la journée, appels au support, incidents d'exécution...).
print("P(> 550 ordres) =", round(stats.poisson.sf(550, mu_ordres), 4))
```

</details>

## Module 3 : Mini-projet, risque de liquidité (rachats)

**Contexte** : votre responsable de gestion veut connaître la probabilité qu'un jour donné, plus de la moitié des ordres soient des rachats (stress de liquidité).

**Hypothèses** : nombre d'ordres du jour ~ Poisson(500). Chaque ordre est un rachat avec une probabilité 0,45 (binomiale).

**Livrable** : 1) simulation de 100 000 jours, 2) probabilité empirique que les rachats dépassent 50 % des ordres, 3) comparaison avec le calcul théorique pour 500 ordres fixes, 4) histogramme et 3 lignes de commentaire.

**Grille** : modèle correct /6, simulation reproductible /4, comparaison théorie/simulation /4, graphique lisible /3, commentaire /3.

### Mini-projet

Réalisez la simulation et le commentaire.

<details><summary>Correction</summary>

```python
jours = 100_000
ordres = rng.poisson(500, jours)               # nombre d'ordres par jour
rachats = rng.binomial(ordres, 0.45)           # parmi ces ordres, combien de rachats
part_rachats = rachats / ordres                # part de rachats dans la journée

p_sim = (part_rachats > 0.5).mean()            # fréquence des jours > 50 % de rachats
p_theo = stats.binom.sf(250, 500, 0.45)        # P(rachats > 250) pour exactement 500 ordres

print(f"P(part de rachats > 50%) simulée   = {p_sim:.4f}")
print(f"P(rachats > 250 | 500 ordres) théorique = {p_theo:.4f}")

plt.hist(part_rachats, bins=60, density=True, alpha=0.7)
plt.axvline(0.5, color="red", linestyle="--", label="Seuil 50 %")
plt.title("Part de rachats dans les ordres du jour")
plt.xlabel("Part de rachats")
plt.legend()
plt.show()
# Commentaire : la part de rachats se concentre autour de 45 %.
# Dépasser 50 % est un événement rare mais non négligeable : il justifie un suivi de liquidité.
# Les deux méthodes donnent des ordres de grandeur proches (le nombre d'ordres varie en simulation).
```

</details>

## Module 4 : QCM de validation

1. \(P(E|F)\) se calcule par : a) \(P(E)\times P(F)\) b) \(P(E,F)/P(F)\) c) \(P(F)/P(E)\) d) \(P(E)+P(F)\)
2. Deux événements sont indépendants si : a) \(P(E|F)=P(E)\) b) \(P(E,F)=0\) c) \(P(E)=P(F)\) d) \(P(E|F)=1\)
3. Pourquoi l'histogramme d'une loi uniforme est-il plat ? a) l'échantillon est trop petit b) toutes les valeurs ont la même densité c) numpy l'impose d) la moyenne est nulle
4. `stats.norm.ppf(0.05, 5, 2)` donne : a) la densité en 0,05 b) le quantile à 5 % c) la probabilité cumulée en 0,05 d) l'écart-type
5. La loi exponentielle modélise : a) un nombre d'événements par jour b) un délai entre deux événements c) un nombre de succès sur n essais d) une moyenne
6. La valeur la plus probable d'une binomiale (n=10, p=0,5) est : a) 0 b) 3 c) 5 d) 10
7. La loi de Poisson modélise : a) un nombre d'événements dans un intervalle fixe b) un délai d'attente c) une somme de rendements d) un quantile
8. Que fait `stats.poisson.sf(550, 500)` ? a) \(P(X=550)\) b) \(P(X\le 550)\) c) \(P(X>550)\) d) le quantile à 550

**Corrigé** : 1-b, 2-a, 3-b, 4-b, 5-b, 6-c, 7-a, 8-c.

## Bonnes pratiques

- Fixer un seed pour la reproductibilité.
- Comparer toujours simulation et théorie pour valider un modèle.
- Utiliser `density=True` pour superposer histogramme et densité.
- Distinguer `pdf`/`pmf` (valeur exacte), `cdf` (jusqu'à), `sf` (au-delà), `ppf` (quantile).
- Les rendements réels ont souvent des queues plus épaisses que la loi normale : la VaR normale peut sous-estimer le risque.

## Extensions possibles

- Loi de Student et loi log-normale pour les rendements.
- Test d'indépendance du khi-deux (`stats.chi2_contingency`) entre âge et souscription.
- Théorème central limite : somme de rendements journaliers.
- Estimation de VaR historique à partir de vraies valeurs liquidatives.
