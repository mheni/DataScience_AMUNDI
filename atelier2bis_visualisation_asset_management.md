# Atelier 2 bis : Visualiser les données avec Python

**Public** : participants gérants d'actifs (asset managers) et équipes en lien avec la clientèle
**Durée** : 1 journée (environ 6 h 30)
**Format** : notebook Jupyter / Google Colab, exercices guidés avec corrections
**Prérequis** : bases de Python et de pandas (Atelier 1)

**Fil rouge** : vous préparez la **revue mensuelle** d'une équipe de gestion. Il vous faut des graphiques clairs pour suivre la performance des fonds, comprendre leur risque, présenter l'allocation, repérer les corrélations et analyser la clientèle.

> Les données sont **fictives**, simulées pour l'atelier. Elles ne proviennent pas d'Amundi. **Chaque ligne de code de visualisation est commentée** : lisez les commentaires, ils expliquent ce que fait la ligne.

## Le programme

| Module | Type de visualisation | Question à laquelle il répond | Durée |
|---|---|---|---|
| 1 | **Courbes** | Comment évolue la valeur d'un fonds ? | 60 min |
| 2 | **Barres** *(ajouté)* | Comment comparer des catégories ? | 30 min |
| 3 | **Histogramme, boîte à moustaches, violon** *(ajoutés)* | Comment se répartissent les valeurs ? | 50 min |
| 4 | **Camembert et anneau** | Quelle est la part de chaque composante ? | 30 min |
| 5 | **Nuage de points et bulles** *(ajoutés)* | Quel lien entre deux ou trois variables ? | 40 min |
| 6 | **Heatmap (carte de chaleur)** | Où sont les valeurs fortes et faibles ? | 40 min |
| 7 | **Visualisation 3D** et graphiques interactifs | Comment représenter trois variables ? | 40 min |
| 8 | **Analyse et visualisation des données clients** | Qui sont nos clients, où est l'encours ? | 70 min |
| 9 | **Autres graphiques utiles** *(ajoutés)* : aire empilée, cascade, radar | Évolution d'une composition, variation d'encours, profil multi-critères | 30 min |
| 10 | Mini-projet, QCM, bilan | | 40 min |

## Objectifs pédagogiques

À la fin de la journée, vous saurez :

1. **Choisir le bon type de graphique** selon la question posée.
2. Construire chaque graphique avec **matplotlib** et **seaborn**, en comprenant le rôle de chaque ligne.
3. Rendre un graphique **lisible et honnête** : titre, axes, unités, légende, couleurs adaptées.
4. Analyser les données clients **visuellement** (répartition, concentration, segments).
5. Assembler plusieurs graphiques dans un **tableau de bord** et l'exporter en image.

## Anatomie d'un graphique matplotlib

Presque tous les graphiques de l'atelier suivent la même recette, que l'on retrouvera dans chaque exemple :

| Étape | Code type | Rôle |
|---|---|---|
| 1. Créer la figure | `fig, ax = plt.subplots(figsize=(10, 4))` | la **figure** est la feuille, `ax` est la **zone de dessin** (les axes) |
| 2. Dessiner | `ax.plot(...)`, `ax.bar(...)`, `ax.hist(...)`... | on choisit le type de graphique |
| 3. Habiller | `ax.set_title(...)`, `ax.set_xlabel(...)`, `ax.legend()` | titre, noms des axes, légende |
| 4. Afficher / sauvegarder | `plt.show()` ou `fig.savefig("nom.png")` | afficher à l'écran ou enregistrer |

## Choisir le bon graphique

| Je veux... | Graphique | À éviter |
|---|---|---|
| suivre une valeur dans le temps | **courbe** | camembert |
| comparer des catégories | **barres** | 3D |
| voir comment se répartissent des valeurs | **histogramme**, boîte à moustaches, violon | moyenne seule |
| montrer des parts d'un tout (peu de catégories) | **camembert / anneau** | plus de 6 parts |
| relier deux variables | **nuage de points** | courbe si pas de notion d'ordre |
| montrer un tableau de chiffres avec des couleurs | **heatmap** | trop de lignes sans annotations |
| représenter trois variables | **3D** ou bulles (taille = 3e variable) | 3D décorative |

## Mise en place

Nous importons les bibliothèques et créons les jeux de données fictifs : des **valeurs liquidatives (VL)** de fonds et de leur indice, un **univers de 80 fonds**, et **2 000 clients**.

```python
import numpy as np                      # calcul numérique et tirages aléatoires
import pandas as pd                     # tableaux de données
import matplotlib.pyplot as plt         # bibliothèque de base pour les graphiques
import seaborn as sns                   # bibliothèque construite sur matplotlib : graphiques statistiques plus simples

sns.set_theme(style="whitegrid")        # applique un style propre : fond clair avec une grille légère
plt.rcParams["figure.dpi"] = 100        # résolution des graphiques affichés
rng = np.random.default_rng(42)         # générateur aléatoire : mêmes données pour tous les participants
```

```python
# ---------- 1) Valeurs liquidatives quotidiennes, jours ouvrés de 2024 à fin novembre 2026 ----------
dates = pd.bdate_range("2024-01-01", "2026-11-30")               # liste des jours ouvrés
T = len(dates)                                                    # nombre de jours
r_indice = rng.normal(0.0004, 0.010, T)                           # rendements quotidiens de l'indice de référence
r_indice[300:340] -= 0.004                                        # on injecte une période de stress (40 jours)

rendements = pd.DataFrame({                                       # rendement quotidien de chaque fonds
    "Indice Europe": r_indice,
    "Fonds Actions": 1.05 * r_indice + rng.normal(0.0001, 0.002, T),        # suit l'indice de près
    "Fonds Diversifié": 0.50 * r_indice + rng.normal(0.00005, 0.0015, T),   # moitié moins sensible
    "Fonds Obligations": 0.15 * r_indice + rng.normal(0.00012, 0.0012, T),  # peu sensible à l'indice actions
    "Fonds Monétaire": 0.00008 + rng.normal(0, 0.00003, T),                 # quasi sans risque
}, index=dates)

vl = 100 * (1 + rendements).cumprod()                             # VL en base 100 au démarrage
```

```python
# ---------- 2) Univers de 80 fonds ----------
n = 80
classes = ["Actions", "Obligations", "Diversifié", "Monétaire", "Immobilier"]
params = {"Actions": (8, 16, 1.4), "Obligations": (3, 5, 0.8), "Diversifié": (5, 9, 1.1),
          "Monétaire": (2.5, 0.5, 0.2), "Immobilier": (4, 7, 1.5)}          # (performance, volatilité, frais) typiques
classe = rng.choice(classes, n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
fonds = pd.DataFrame({
    "nom_fonds": [f"Fonds {c[:3].upper()} {i + 1:02d}" for i, c in enumerate(classe)],
    "classe_actifs": classe,
    "style": rng.choice(["Actif", "Passif"], n, p=[0.6, 0.4]),
    "encours_meur": np.round(rng.lognormal(6.3, 0.9, n), 0),
})
fonds["volatilite_pct"] = [abs(rng.normal(params[c][1], params[c][1] * 0.15)) for c in classe]
fonds["perf_1a_pct"] = [rng.normal(params[c][0], params[c][1] * 0.5) for c in classe]
fonds["frais_pct"] = [max(0.05, rng.normal(params[c][2], 0.15)) for c in classe]
fonds["esg_score"] = np.clip(rng.normal(4, 1.5, n), 1, 7)

# ---------- 3) 2 000 clients ----------
m = 2000
canal = rng.choice(["Réseaux partenaires", "Épargne salariale", "Assureurs", "Institutionnels et entreprises"],
                   m, p=[0.50, 0.38, 0.05, 0.07])
moyenne_log = {"Réseaux partenaires": 9.5, "Épargne salariale": 8.8, "Assureurs": 15.0, "Institutionnels et entreprises": 14.5}
clients = pd.DataFrame({
    "canal": canal,
    "encours_eur": [np.exp(rng.normal(moyenne_log[c], 1.0)) for c in canal],        # encours détenu par client
    "anciennete_ans": rng.integers(0, 21, m),
    "nb_souscriptions": rng.poisson(3, m),
    "date_entree": pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 365 * 7 + 330, m), unit="D"),
})
particulier = np.isin(canal, ["Réseaux partenaires", "Épargne salariale"])         # l'âge n'existe que pour les personnes
clients["age"] = np.where(particulier, np.clip(rng.normal(48, 13, m), 18, 90).round(), np.nan)
# Profil de risque : plus on est âgé, plus on est prudent
proba_prudent = np.clip((clients["age"].fillna(50) - 30) / 60, 0.1, 0.7)
tirage = rng.random(m)
clients["profil_risque"] = np.where(tirage < proba_prudent, "Prudent",
                                    np.where(tirage < proba_prudent + 0.3, "Équilibré", "Dynamique"))
print(vl.shape, fonds.shape, clients.shape)
```

# Module 1 : Les courbes

## À quoi ça sert ?

La **courbe** est le graphique du temps : valeur liquidative, performance cumulée, volatilité glissante, encours. Elle répond à : *comment cela évolue-t-il ?*

## Les bons réflexes

- Mettre le **temps en abscisse** (axe horizontal).
- Comparer plusieurs fonds en **base 100** pour qu'ils partent du même point.
- Limiter à **5 courbes** pour rester lisible.
- Annoter les **événements** (stress de marché, changement de gérant).

```python
# Exemple commenté : la courbe de la VL du fonds actions
fig, ax = plt.subplots(figsize=(10, 4))                          # crée la feuille (10 pouces sur 4) et la zone de dessin ax
ax.plot(vl.index, vl["Fonds Actions"],                           # trace une courbe : abscisse = les dates, ordonnée = les VL
        color="tab:blue", linewidth=1.5,                         # couleur bleue et épaisseur de trait
        label="Fonds Actions")                                   # nom de la courbe, repris par la légende
ax.set_title("Valeur liquidative du fonds actions (base 100)")   # titre du graphique
ax.set_xlabel("Date")                                            # nom de l'axe horizontal
ax.set_ylabel("VL (base 100)")                                   # nom de l'axe vertical, avec son unité
ax.legend()                                                      # affiche la légende (les noms des courbes)
ax.grid(alpha=0.3)                                               # grille discrète (alpha = transparence)
plt.show()                                                       # affiche le graphique
```

### Exercice 1.1 : comparer plusieurs fonds en base 100

Tracez sur un même graphique les 5 séries de `vl`. L'indice doit être en noir pointillé et plus épais.

Indice : une boucle `for nom in vl.columns` permet de tracer chaque série ; `linestyle="--"` donne des pointillés.

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(11, 4.5))                        # figure plus large pour 5 courbes
for nom in vl.columns:                                           # on parcourt les 5 séries : une courbe par tour de boucle
    if nom == "Indice Europe":                                   # cas particulier : l'indice de référence
        ax.plot(vl.index, vl[nom], color="black", linestyle="--", linewidth=2, label=nom)   # noir, pointillé, épais
    else:                                                        # tous les autres fonds
        ax.plot(vl.index, vl[nom], linewidth=1.4, label=nom)     # couleur choisie automatiquement par matplotlib
ax.axhline(100, color="gray", linewidth=0.8)                     # ligne horizontale à 100 : le point de départ
ax.set_title("VL en base 100 : fonds et indice de référence")    # titre
ax.set_ylabel("VL (base 100)")                                   # axe vertical
ax.legend(loc="upper left", ncol=2)                              # légende en haut à gauche, sur 2 colonnes
plt.show()                                                       # affiche
```

</details>

### Exercice 1.2 : moyenne mobile et zone colorée

Pour le fonds actions :

1. Calculez la moyenne mobile sur 50 jours (`.rolling(50).mean()`).
2. Tracez la VL et la moyenne mobile.
3. Colorez en vert la zone où la VL est **au-dessus** de sa moyenne mobile et en rouge là où elle est **en dessous** (`ax.fill_between`).

<details><summary>Correction</summary>

```python
serie = vl["Fonds Actions"]                                      # la VL du fonds actions
moy50 = serie.rolling(50).mean()                                 # moyenne des 50 derniers jours, jour après jour

fig, ax = plt.subplots(figsize=(11, 4.5))                        # figure et zone de dessin
ax.plot(serie.index, serie, color="tab:blue", label="VL")        # courbe de la VL
ax.plot(moy50.index, moy50, color="orange", linewidth=2, label="Moyenne mobile 50 jours")   # courbe de la moyenne mobile
ax.fill_between(serie.index, serie, moy50,                       # remplit l'espace entre les deux courbes...
                where=(serie >= moy50).to_numpy(),               # ...uniquement quand la VL est au-dessus de la moyenne
                color="green", alpha=0.25)                       # vert transparent
ax.fill_between(serie.index, serie, moy50,                       # même remplissage...
                where=(serie < moy50).to_numpy(),                # ...quand la VL est en dessous
                color="red", alpha=0.25)                         # rouge transparent
ax.set_title("Fonds actions : VL et moyenne mobile à 50 jours")  # titre
ax.legend()                                                      # légende
plt.show()                                                       # affiche
```

</details>

### Exercice 1.3 : deux échelles sur le même graphique

Tracez la VL du fonds actions (axe de gauche) et sa **volatilité glissante annualisée sur 21 jours** (axe de droite, en rouge). La volatilité se calcule avec `rendements["Fonds Actions"].rolling(21).std() * np.sqrt(252) * 100`.

Indice : `ax2 = ax.twinx()` crée un second axe vertical à droite qui partage l'axe du temps.

<details><summary>Correction</summary>

```python
vol21 = rendements["Fonds Actions"].rolling(21).std() * np.sqrt(252) * 100   # volatilité des 21 derniers jours, en % par an

fig, ax = plt.subplots(figsize=(11, 4.5))                        # axe de gauche
ax.plot(vl.index, vl["Fonds Actions"], color="tab:blue")         # VL en bleu
ax.set_ylabel("VL (base 100)", color="tab:blue")                 # nom de l'axe de gauche, de la même couleur que la courbe

ax2 = ax.twinx()                                                 # crée un deuxième axe vertical, à droite
ax2.plot(vol21.index, vol21, color="tab:red", alpha=0.7)         # volatilité en rouge, un peu transparente
ax2.set_ylabel("Volatilité 21 jours (% annualisé)", color="tab:red")   # nom de l'axe de droite
ax2.grid(False)                                                  # pas de grille sur le 2e axe (éviter la surcharge)

ax.set_title("VL et volatilité glissante du fonds actions")      # titre commun
plt.show()                                                       # affiche
# Lecture : la volatilité grimpe pendant les périodes de baisse. Deux échelles différentes sur un même graphique
# peuvent tromper : toujours colorer chaque axe comme sa courbe.
```

</details>

### Exercice 1.4 : annoter un événement

1. Calculez la baisse maximale (drawdown) du fonds actions : `vl["Fonds Actions"] / vl["Fonds Actions"].cummax() - 1`.
2. Tracez la VL, surlignez la période de stress (jours 300 à 339) avec `ax.axvspan`.
3. Ajoutez une flèche et un texte (`ax.annotate`) sur le point le plus bas du drawdown.

<details><summary>Correction</summary>

```python
serie = vl["Fonds Actions"]                                      # VL du fonds actions
drawdown = serie / serie.cummax() - 1                            # écart au plus haut historique, jour par jour
date_min = drawdown.idxmin()                                     # la date du pire creux
pire = drawdown.min() * 100                                      # la valeur du pire creux, en %

fig, ax = plt.subplots(figsize=(11, 4.5))                        # figure
ax.plot(serie.index, serie, color="tab:blue")                    # courbe de la VL
ax.axvspan(dates[300], dates[339], color="red", alpha=0.12,      # bande verticale colorée entre deux dates...
           label="Période de stress")                            # ...avec un nom pour la légende
ax.annotate(f"Pire creux : {pire:.0f} %",                        # texte de l'annotation
            xy=(date_min, serie[date_min]),                      # point visé par la flèche
            xytext=(date_min, serie[date_min] + 15),             # position du texte (15 points plus haut)
            arrowprops=dict(arrowstyle="->", color="black"))     # dessine une flèche entre le texte et le point
ax.set_title("Fonds actions : période de stress et pire creux")  # titre
ax.legend()                                                      # légende
plt.show()                                                       # affiche
```

</details>

## À retenir (module 1)

- `ax.plot` trace une courbe ; `ax.fill_between` colore une zone ; `ax.twinx()` ajoute un deuxième axe.
- Comparer en **base 100**, annoter les **événements**, ne pas dépasser 5 courbes.

# Module 2 : Les barres *(type ajouté)*

## À quoi ça sert ?

Le graphique en **barres** compare des **catégories** : performance par fonds, encours par classe d'actifs, collecte par canal. Plus précis qu'un camembert pour comparer des valeurs, il est souvent le meilleur choix.

```python
# Exemple commenté : encours total par classe d'actifs
encours_classe = fonds.groupby("classe_actifs")["encours_meur"].sum().sort_values(ascending=False) / 1000   # Md EUR, trié

fig, ax = plt.subplots(figsize=(8, 4))                           # figure
barres = ax.bar(encours_classe.index, encours_classe.values,     # une barre par classe : noms en abscisse, hauteur = encours
                color="tab:blue")                                # couleur des barres
ax.bar_label(barres, fmt="%.1f")                                 # écrit la valeur au-dessus de chaque barre (1 décimale)
ax.set_title("Encours par classe d'actifs")                      # titre
ax.set_ylabel("Encours (Md EUR)")                                # axe vertical avec son unité
plt.show()                                                       # affiche
```

### Exercice 2.1 : barres horizontales, les 10 plus gros fonds

Tracez en barres horizontales (`ax.barh`) les 10 fonds ayant le plus gros encours, du plus grand au plus petit en lisant de haut en bas, avec la valeur affichée au bout de chaque barre.

Indice : `fonds.nlargest(10, "encours_meur")` ; `ax.invert_yaxis()` met la plus grande barre en haut.

<details><summary>Correction</summary>

```python
top10 = fonds.nlargest(10, "encours_meur")                       # les 10 lignes avec le plus grand encours

fig, ax = plt.subplots(figsize=(8, 4.5))                         # figure
barres = ax.barh(top10["nom_fonds"], top10["encours_meur"],      # barres horizontales : noms à gauche, longueur = encours
                 color="tab:blue")                               # couleur
ax.bar_label(barres, fmt="%.0f", padding=3)                      # valeur au bout de chaque barre, avec un petit espace
ax.invert_yaxis()                                                # inverse l'axe : le plus gros fonds est en haut
ax.set_title("Les 10 plus gros fonds par encours")               # titre
ax.set_xlabel("Encours (M EUR)")                                 # unité
plt.show()                                                       # affiche
# Les barres horizontales sont idéales quand les noms sont longs.
```

</details>

### Exercice 2.2 : barres groupées et empilées

À partir de l'univers de fonds :

1. Calculez l'encours (en Md EUR) par classe d'actifs et par style (`pivot_table` avec `aggfunc="sum"`).
2. Tracez des **barres groupées** (une barre par style, côte à côte).
3. Tracez des **barres empilées** (`stacked=True`). Dans quel cas préférer l'une ou l'autre ?

<details><summary>Correction</summary>

```python
tableau = fonds.pivot_table(index="classe_actifs", columns="style", values="encours_meur", aggfunc="sum") / 1000   # Md EUR

fig, axes = plt.subplots(1, 2, figsize=(12, 4))                  # 2 graphiques côte à côte
tableau.plot(kind="bar", ax=axes[0])                             # barres groupées : un groupe par classe, une barre par style
axes[0].set_title("Barres groupées : comparer les styles")       # titre du graphique de gauche
axes[0].set_ylabel("Encours (Md EUR)")                           # unité
tableau.plot(kind="bar", stacked=True, ax=axes[1])               # barres empilées : les styles s'additionnent
axes[1].set_title("Barres empilées : voir le total")             # titre du graphique de droite
plt.tight_layout()                                               # ajuste les marges pour éviter les chevauchements
plt.show()                                                       # affiche
# Groupées : comparer précisément les catégories entre elles. Empilées : voir le total et la composition.
```

</details>

# Module 3 : Histogramme, boîte à moustaches et violon *(types ajoutés)*

## À quoi ça sert ?

Une moyenne cache la dispersion. Ces graphiques montrent **comment se répartissent les valeurs** :

- l'**histogramme** compte combien de valeurs tombent dans chaque intervalle (une « barre » = un intervalle) ;
- la **boîte à moustaches** résume une distribution : la boîte contient la moitié centrale des valeurs, le trait au milieu est la médiane, les points isolés sont les valeurs atypiques ;
- le **violon** ajoute la forme de la distribution.

Usages : rendements quotidiens (risque de perte), distribution des performances des fonds d'une catégorie, des frais, des encours.

```python
# Exemple commenté : histogramme des rendements quotidiens du fonds actions
rend = rendements["Fonds Actions"] * 100                          # rendements quotidiens en %

fig, ax = plt.subplots(figsize=(8, 4))                            # figure
ax.hist(rend, bins=40, color="tab:blue", edgecolor="white")       # histogramme : 40 intervalles, contours blancs pour la lisibilité
ax.axvline(rend.mean(), color="black", linestyle="--",            # trait vertical à la moyenne
           label=f"Moyenne : {rend.mean():.2f} %")                # texte de légende avec la valeur
ax.axvline(rend.quantile(0.05), color="red", linestyle="--",      # trait vertical au seuil des 5 % pires jours
           label=f"5 % pires jours : {rend.quantile(0.05):.2f} %")
ax.set_title("Rendements quotidiens du fonds actions")            # titre
ax.set_xlabel("Rendement quotidien (%)")                          # axe horizontal : la valeur étudiée
ax.set_ylabel("Nombre de jours")                                  # axe vertical : le nombre d'observations
ax.legend()                                                       # légende
plt.show()                                                        # affiche
```

### Exercice 3.1 : comparer deux distributions

Superposez les histogrammes des rendements quotidiens du fonds actions et du fonds diversifié, sur la même échelle (`density=True` met les histogrammes à la même surface, ce qui permet de les comparer). Que dit le graphique du risque de chacun ?

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(9, 4))                            # figure
for nom, couleur in [("Fonds Actions", "tab:blue"), ("Fonds Diversifié", "tab:orange")]:   # deux fonds, deux couleurs
    ax.hist(rendements[nom] * 100, bins=40, density=True,         # histogramme normalisé pour comparer les formes
            alpha=0.55, color=couleur, label=nom)                 # alpha : transparence pour voir la superposition
ax.set_title("Distribution des rendements quotidiens")            # titre
ax.set_xlabel("Rendement quotidien (%)")                          # axe horizontal
ax.set_ylabel("Densité")                                          # axe vertical
ax.legend()                                                       # légende
plt.show()                                                        # affiche
# Le fonds actions est plus étalé (rendements plus dispersés) : son risque au jour le jour est plus élevé.
# Le diversifié est resserré autour de zéro.
```

</details>

### Exercice 3.2 : histogramme avec courbe de densité (seaborn)

Avec `sns.histplot`, tracez la distribution des performances à 1 an de l'univers de fonds, avec une courbe lissée (`kde=True`).

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(8, 4))                            # figure
sns.histplot(data=fonds, x="perf_1a_pct", bins=20, kde=True,      # histogramme + courbe de densité lissée, en une ligne
             color="tab:green", ax=ax)                            # couleur, et zone de dessin à utiliser
ax.set_title("Performances à 1 an des fonds de l'univers")        # titre
ax.set_xlabel("Performance à 1 an (%)")                           # axe horizontal
ax.set_ylabel("Nombre de fonds")                                  # axe vertical
plt.show()                                                        # affiche
# La distribution est étalée : la performance dépend beaucoup de la classe d'actifs (voir exercice suivant).
```

</details>

### Exercice 3.3 : boîte à moustaches et violon par classe d'actifs

Comparez les performances à 1 an selon la classe d'actifs avec `sns.boxplot` (à gauche) et `sns.violinplot` (à droite). Quelle classe est la plus dispersée ?

<details><summary>Correction</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))                 # deux graphiques côte à côte
sns.boxplot(data=fonds, x="classe_actifs", y="perf_1a_pct",       # boîtes : une par classe d'actifs
            hue="classe_actifs", legend=False, ax=axes[0])        # couleur par classe, sans légende redondante
axes[0].set_title("Boîte à moustaches")                           # titre de gauche
axes[0].set_xlabel("")                                            # on retire le nom de l'axe, les classes se lisent seules
axes[0].set_ylabel("Performance à 1 an (%)")                      # axe vertical
sns.violinplot(data=fonds, x="classe_actifs", y="perf_1a_pct",    # violons : même données, forme de la distribution en plus
               hue="classe_actifs", legend=False, inner="quartile", ax=axes[1])   # traits internes = quartiles
axes[1].set_title("Violon")                                       # titre de droite
axes[1].set_xlabel("")                                            # idem
axes[1].set_ylabel("")                                            # l'axe vertical est le même que celui de gauche
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche
# Les actions sont les plus dispersées (grande boîte, longues moustaches) ; le monétaire est quasiment un trait.
```

</details>

# Module 4 : Camembert et anneau

## À quoi ça sert ?

Le **camembert** (ou *pie chart*) montre la **part de chaque composante dans un tout** : allocation d'un portefeuille, répartition de l'encours par classe d'actifs. L'**anneau** (*donut*) est un camembert troué, dans lequel on peut écrire le total.

## Quand l'éviter ?

- Plus de **5 ou 6 parts** : les petites parts deviennent illisibles.
- Pour **comparer** des parts proches : l'œil compare mal les angles. Les barres sont plus précises.
- Les valeurs doivent former un **tout** (la somme a un sens).

```python
# Allocation d'un portefeuille type (en %)
allocation = {"Actions Europe": 35, "Actions Monde": 20, "Obligations d'États": 18,
              "Obligations d'entreprises": 12, "Immobilier": 6, "Monétaire": 5, "Matières premières": 4}
```

### Exercice 4.1 : le camembert

Tracez l'allocation en camembert, avec les pourcentages affichés dans chaque part, un départ à 90° et la plus grosse part légèrement détachée (`explode`).

<details><summary>Correction</summary>

```python
noms = list(allocation.keys())                                    # les libellés des parts
valeurs = list(allocation.values())                               # les poids
decalage = [0.08 if v == max(valeurs) else 0 for v in valeurs]    # 0.08 pour la plus grosse part, 0 pour les autres

fig, ax = plt.subplots(figsize=(7, 7))                            # figure carrée : un camembert doit rester rond
ax.pie(valeurs,                                                   # tailles des parts
       labels=noms,                                               # nom écrit à côté de chaque part
       autopct="%1.0f%%",                                         # écrit le pourcentage dans la part, sans décimale
       startangle=90,                                             # la première part démarre en haut
       explode=decalage,                                          # détache la plus grosse part
       colors=sns.color_palette("Set2"))                          # palette de couleurs douces
ax.set_title("Allocation du portefeuille")                        # titre
plt.show()                                                        # affiche
# Avec 7 parts, les petites tranches (Matières premières, Monétaire) sont déjà difficiles à lire.
```

</details>

### Exercice 4.2 : l'anneau avec le total au centre

Transformez le camembert en anneau (`wedgeprops=dict(width=0.4)`) et écrivez « 100 % » au centre avec `ax.text`.

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(7, 7))                            # figure carrée
ax.pie(valeurs, labels=noms, autopct="%1.0f%%", startangle=90,    # mêmes paramètres que le camembert
       wedgeprops=dict(width=0.4, edgecolor="white"),             # width=0.4 : on creuse le centre ; contour blanc entre les parts
       colors=sns.color_palette("Set2"), pctdistance=0.8)         # pctdistance : les % se placent dans l'anneau
ax.text(0, 0, "Portefeuille\n100 %", ha="center", va="center",   # texte au centre (coordonnées 0,0), centré
        fontsize=14, fontweight="bold")                           # taille et gras
ax.set_title("Allocation en anneau")                              # titre
plt.show()                                                        # affiche
```

</details>

### Exercice 4.3 : l'alternative en barres

Représentez la même allocation en barres horizontales triées. Que gagne-t-on en lisibilité par rapport au camembert ?

<details><summary>Correction</summary>

```python
serie = pd.Series(allocation).sort_values()                       # transforme le dictionnaire en série et la trie

fig, ax = plt.subplots(figsize=(8, 4))                            # figure
barres = ax.barh(serie.index, serie.values, color="tab:blue")     # une barre horizontale par composante
ax.bar_label(barres, fmt="%d %%", padding=3)                      # pourcentage au bout de chaque barre
ax.set_title("Allocation du portefeuille en barres triées")       # titre
ax.set_xlabel("Poids (%)")                                        # unité
plt.show()                                                        # affiche
# Les barres triées permettent de comparer précisément chaque poids, y compris les petits. Le camembert garde
# l'avantage de montrer immédiatement que l'ensemble forme un tout : il se garde pour 3 à 5 parts.
```

</details>

# Module 5 : Nuage de points et bulles *(types ajoutés)*

## À quoi ça sert ?

Le **nuage de points** (*scatter*) montre la **relation entre deux variables** : une position horizontale, une position verticale, un point par fonds. Le graphique emblématique du gérant est le **risque / rendement** : volatilité en abscisse, performance en ordonnée.

Le **graphique à bulles** ajoute une troisième variable avec la **taille** des points (par exemple l'encours), et la **couleur** peut en ajouter une quatrième (la classe d'actifs).

```python
# Exemple commenté : nuage risque / rendement
fig, ax = plt.subplots(figsize=(8, 5))                            # figure
ax.scatter(fonds["volatilite_pct"], fonds["perf_1a_pct"],         # un point par fonds : x = volatilité, y = performance
           alpha=0.7, color="tab:blue")                           # alpha : transparence pour voir les points qui se superposent
ax.set_title("Risque / rendement des fonds")                      # titre
ax.set_xlabel("Volatilité (%)")                                   # axe horizontal : le risque
ax.set_ylabel("Performance à 1 an (%)")                           # axe vertical : le rendement
plt.show()                                                        # affiche
```

### Exercice 5.1 : bulles colorées par classe d'actifs

Avec `sns.scatterplot`, représentez le risque / rendement avec la **couleur** par classe d'actifs (`hue`) et la **taille** des bulles proportionnelle à l'encours (`size`). Étiquetez le plus gros fonds avec `ax.annotate`.

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(9, 5.5))                          # figure
sns.scatterplot(data=fonds, x="volatilite_pct", y="perf_1a_pct",  # position : risque en x, rendement en y
                hue="classe_actifs",                              # couleur selon la classe d'actifs
                size="encours_meur", sizes=(30, 500),             # taille selon l'encours, de 30 à 500 points
                alpha=0.7, ax=ax)                                 # transparence, zone de dessin
plus_gros = fonds.loc[fonds["encours_meur"].idxmax()]             # la ligne du fonds le plus gros
ax.annotate(plus_gros["nom_fonds"],                               # texte : son nom
            xy=(plus_gros["volatilite_pct"], plus_gros["perf_1a_pct"]),    # point visé
            xytext=(10, 10), textcoords="offset points",          # texte décalé de 10 points pour ne pas masquer la bulle
            arrowprops=dict(arrowstyle="->"))                     # flèche
ax.set_title("Risque / rendement (taille = encours, couleur = classe d'actifs)")   # titre
ax.set_xlabel("Volatilité (%)")                                   # axe horizontal
ax.set_ylabel("Performance à 1 an (%)")                           # axe vertical
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)    # légende placée à droite du graphique
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche
# On lit quatre informations en un coup d'œil : risque, rendement, taille et famille de chaque fonds.
```

</details>

### Exercice 5.2 : droite de tendance entre frais et performance

Avec `sns.regplot`, tracez la relation entre les frais et la performance à 1 an, avec la droite de tendance en rouge. Les frais élevés vont-ils avec une meilleure performance ?

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(7, 4.5))                          # figure
sns.regplot(data=fonds, x="frais_pct", y="perf_1a_pct",           # nuage de points + droite de tendance en une ligne
            scatter_kws={"alpha": 0.5},                           # style des points : semi-transparents
            line_kws={"color": "red"}, ax=ax)                     # style de la droite : rouge
ax.set_title("Frais de gestion et performance à 1 an")            # titre
ax.set_xlabel("Frais de gestion (%)")                             # axe horizontal
ax.set_ylabel("Performance à 1 an (%)")                           # axe vertical
plt.show()                                                        # affiche
# La droite monte légèrement : les fonds chers sont plutôt les fonds actions, plus risqués et plus performants. Attention :
# un lien entre deux variables ne prouve pas que l'une cause l'autre (ici la classe d'actifs explique les deux).
```

</details>

### Exercice 5.3 (bonus) : toutes les relations d'un coup

Avec `sns.pairplot`, tracez une matrice de nuages de points entre `volatilite_pct`, `perf_1a_pct` et `frais_pct`, colorés par classe d'actifs.

<details><summary>Correction</summary>

```python
sns.pairplot(fonds[["volatilite_pct", "perf_1a_pct", "frais_pct", "classe_actifs"]],   # on garde 3 variables + la classe
             hue="classe_actifs",                                 # couleur par classe d'actifs
             height=2.4)                                          # taille de chaque petit graphique
plt.show()                                                        # affiche
# La diagonale montre la distribution de chaque variable ; le reste montre chaque couple de variables.
# Très utile pour explorer un nouveau jeu de données avant de modéliser.
```

</details>

# Module 6 : La heatmap (carte de chaleur)

## À quoi ça sert ?

Une **heatmap** transforme un **tableau de chiffres en couleurs** : une case = une valeur, la couleur indique son niveau. Elle fait ressortir en un instant les zones fortes et faibles. Usages en gestion d'actifs :

- **matrice de corrélation** entre fonds (diversification) ;
- **performances mensuelles** par année ;
- **collecte** par canal et par mois ;
- **encours moyen** par profil de client.

## Les bons réflexes

- Choisir une palette **divergente** (rouge ↔ vert, ou bleu ↔ rouge) quand les valeurs ont un **centre** (0 pour une performance, 0 pour une corrélation).
- Choisir une palette **progressive** (clair → foncé) pour des quantités (encours).
- **Annoter** les cases avec la valeur dès que le tableau est petit.

### Exercice 6.1 : la matrice de corrélation

1. Calculez la corrélation entre les rendements quotidiens des 5 séries (`rendements.corr()`).
2. Tracez-la en heatmap annotée avec `sns.heatmap`, palette `coolwarm` centrée sur 0, valeurs entre -1 et 1.
3. Quelles séries sont les plus diversifiantes par rapport à l'indice ?

<details><summary>Correction</summary>

```python
corr = rendements.corr()                                          # tableau 5 x 5 : corrélation de chaque couple de séries

fig, ax = plt.subplots(figsize=(7, 5.5))                          # figure
sns.heatmap(corr,                                                 # le tableau à colorer
            annot=True, fmt=".2f",                                # écrit la valeur dans chaque case, avec 2 décimales
            cmap="coolwarm", center=0,                            # palette rouge/bleu, avec le blanc placé sur 0
            vmin=-1, vmax=1,                                      # échelle fixée entre -1 et 1 : comparable d'un graphique à l'autre
            linewidths=0.5,                                       # petit trait blanc entre les cases
            cbar_kws={"label": "Corrélation"},                    # titre de la barre de couleur
            ax=ax)                                                # zone de dessin
ax.set_title("Corrélation des rendements quotidiens")             # titre
plt.xticks(rotation=30, ha="right")                               # incline les noms de colonnes pour qu'ils ne se chevauchent pas
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche
# L'indice et le fonds actions sont très corrélés (0,98, case rouge foncé). Les obligations le sont moins (0,76) et le
# monétaire pas du tout (environ 0) : c'est le meilleur diversifiant, au prix d'un rendement faible.
```

</details>

### Exercice 6.2 : le calendrier des performances mensuelles

1. Calculez la performance mensuelle du fonds actions : `(1 + rendements["Fonds Actions"]).resample("ME").prod() - 1`.
2. Construisez un tableau années (lignes) × mois (colonnes) en %.
3. Tracez-le en heatmap rouge/vert centrée sur 0. Repérez les mois de stress.

<details><summary>Correction</summary>

```python
perf_mensuelle = (1 + rendements["Fonds Actions"]).resample("ME").prod() - 1   # performance de chaque mois (fin de mois)

tab = perf_mensuelle.to_frame("perf")                             # transforme la série en tableau à une colonne
tab["annee"] = tab.index.year                                     # colonne : l'année de chaque mois
tab["mois"] = tab.index.month                                     # colonne : le numéro du mois
calendrier = tab.pivot(index="annee", columns="mois", values="perf") * 100   # lignes = années, colonnes = mois, en %

fig, ax = plt.subplots(figsize=(11, 3))                           # figure large et basse
sns.heatmap(calendrier, annot=True, fmt=".1f",                    # valeur dans chaque case, 1 décimale
            cmap="RdYlGn", center=0,                              # rouge (négatif) -> jaune -> vert (positif), centré sur 0
            cbar_kws={"label": "Performance mensuelle (%)"}, ax=ax)   # barre de couleur et zone de dessin
ax.set_title("Fonds actions : performance mensuelle (%)")         # titre
ax.set_xlabel("Mois")                                             # axe horizontal
ax.set_ylabel("Année")                                            # axe vertical
plt.show()                                                        # affiche
# Les cases rouges se regroupent autour de la période de stress. Les cases vides (fin 2026) sont les mois à venir.
```

</details>

### Exercice 6.3 : performance moyenne par classe d'actifs et par style

Calculez la performance à 1 an moyenne par classe d'actifs (lignes) et par style (colonnes) avec `pivot_table`, puis tracez-la en heatmap annotée avec une palette progressive (`YlGnBu`).

<details><summary>Correction</summary>

```python
croise = fonds.pivot_table(index="classe_actifs", columns="style",     # lignes = classes, colonnes = styles
                           values="perf_1a_pct", aggfunc="mean")       # valeur = performance moyenne

fig, ax = plt.subplots(figsize=(5, 4))                            # figure
sns.heatmap(croise, annot=True, fmt=".1f", cmap="YlGnBu",         # palette progressive : clair = faible, foncé = élevé
            cbar_kws={"label": "Performance moyenne (%)"}, ax=ax) # barre de couleur
ax.set_title("Performance moyenne à 1 an")                        # titre
ax.set_xlabel("Style de gestion")                                 # axe horizontal
ax.set_ylabel("Classe d'actifs")                                  # axe vertical
plt.show()                                                        # affiche
```

</details>

# Module 7 : La visualisation 3D et les graphiques interactifs

## À quoi ça sert ?

La 3D représente **trois variables à la fois** : par exemple volatilité, frais et performance. Deux grandes formes :

- le **nuage de points 3D** : un point par fonds ;
- la **surface 3D** : une « montagne » qui montre comment une valeur varie selon deux facteurs.

## Précaution importante

Un graphique 3D **fixe** est difficile à lire : les perspectives déforment les distances et des points peuvent se masquer. On le réserve aux cas où la 3e dimension est essentielle, et on privilégie :

- des **bulles** (taille = 3e variable) ou une **heatmap / carte de contours** (alternatives 2D) ;
- des graphiques 3D **interactifs** que l'on peut faire pivoter (Plotly).

### Exercice 7.1 : nuage de points 3D

Représentez les fonds en 3D : volatilité (axe x), frais (axe y), performance (axe z), couleur par classe d'actifs. Tournez la vue avec `ax.view_init`.

<details><summary>Correction</summary>

```python
fig = plt.figure(figsize=(9, 7))                                  # figure
ax = fig.add_subplot(projection="3d")                             # crée une zone de dessin à 3 dimensions
for classe_nom, sous in fonds.groupby("classe_actifs"):           # un nuage par classe d'actifs (pour avoir une couleur et une légende par classe)
    ax.scatter(sous["volatilite_pct"], sous["frais_pct"], sous["perf_1a_pct"],   # position x, y, z de chaque fonds
               label=classe_nom, s=35, alpha=0.8)                 # nom pour la légende, taille et transparence des points
ax.set_xlabel("Volatilité (%)")                                   # nom de l'axe x
ax.set_ylabel("Frais (%)")                                        # nom de l'axe y
ax.set_zlabel("Performance 1 an (%)")                             # nom de l'axe z
ax.set_title("Fonds : volatilité, frais et performance")          # titre
ax.view_init(elev=20, azim=-60)                                   # angle de vue : élévation 20°, rotation -60°
ax.legend(loc="upper left")                                       # légende
plt.show()                                                        # affiche
# Essayez azim=30 ou elev=50 : l'angle change la lecture. C'est la limite de la 3D fixe.
```

</details>

### Exercice 7.2 : surface 3D

On souhaite visualiser une « performance nette théorique » en fonction de la volatilité et des frais. Construisez une grille (`np.meshgrid`), calculez la performance sur la grille et tracez-la avec `ax.plot_surface`.

La grille et la valeur théorique vous sont fournies.

<details><summary>Correction</summary>

```python
vol_axe = np.linspace(2, 20, 40)                                  # 40 valeurs de volatilité, de 2 % à 20 %
frais_axe = np.linspace(0.1, 2.0, 40)                             # 40 valeurs de frais, de 0,1 % à 2 %
V, F = np.meshgrid(vol_axe, frais_axe)                            # grille 40 x 40 : toutes les combinaisons volatilité/frais
# Performance nette fictive : elle augmente avec le risque pris (prime de risque) et diminue avec les frais
Z = 1.5 + 0.35 * V - 0.012 * V ** 2 - 2.0 * F

fig = plt.figure(figsize=(9, 7))                                  # figure
ax = fig.add_subplot(projection="3d")                             # zone de dessin 3D
surface = ax.plot_surface(V, F, Z, cmap="viridis", edgecolor="none")   # trace la surface, colorée selon la hauteur
fig.colorbar(surface, shrink=0.6, label="Performance nette (%)")  # barre de couleur
ax.set_xlabel("Volatilité (%)")                                   # axe x
ax.set_ylabel("Frais (%)")                                        # axe y
ax.set_zlabel("Performance nette (%)")                            # axe z
ax.set_title("Performance nette théorique : risque et frais")     # titre
ax.view_init(elev=25, azim=-130)                                  # angle de vue
plt.show()                                                        # affiche
```

</details>

### Exercice 7.3 : l'alternative 2D, la carte de contours

Représentez la même grille avec `ax.contourf` (zones colorées) et `ax.contour` (lignes de niveau annotées). Quelle version est la plus facile à lire pour un comité ?

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(8, 5.5))                          # figure en 2D cette fois
zones = ax.contourf(V, F, Z, levels=15, cmap="viridis")           # zones colorées par niveau de performance (15 niveaux)
lignes = ax.contour(V, F, Z, levels=8, colors="white", linewidths=0.6)   # lignes de niveau (comme des courbes de niveau sur une carte)
ax.clabel(lignes, fmt="%.1f", fontsize=8)                         # écrit la valeur sur chaque ligne
fig.colorbar(zones, label="Performance nette (%)")                # barre de couleur
ax.set_xlabel("Volatilité (%)")                                   # axe horizontal
ax.set_ylabel("Frais (%)")                                        # axe vertical
ax.set_title("Carte de contours : performance nette théorique")   # titre
plt.show()                                                        # affiche
# La version 2D se lit exactement : on suit une ligne pour trouver toutes les combinaisons qui donnent la même performance.
```

</details>

### Exercice 7.4 : graphiques interactifs avec Plotly

1. Tracez un nuage 3D interactif des fonds (`px.scatter_3d`) : volatilité, frais, performance, couleur par classe, taille par encours, nom du fonds au survol.
2. Tracez une **carte arborescente** (`px.treemap`) : l'encours des fonds par classe d'actifs puis par style, colorée par la performance.

Dans le notebook, vous pouvez faire pivoter, zoomer et survoler.

<details><summary>Correction</summary>

```python
import plotly.express as px                                      # bibliothèque de graphiques interactifs

fig = px.scatter_3d(fonds,                                        # tableau de données
                    x="volatilite_pct", y="frais_pct", z="perf_1a_pct",   # les trois axes
                    color="classe_actifs",                        # couleur par classe d'actifs
                    size="encours_meur",                          # taille des points selon l'encours
                    hover_name="nom_fonds",                       # texte affiché au survol de la souris
                    opacity=0.8)                                  # transparence
fig.update_layout(title="Fonds en 3D (interactif)", height=600)   # titre et hauteur
fig.show()                                                        # affiche le graphique interactif

fig2 = px.treemap(fonds,                                          # tableau de données
                  path=["classe_actifs", "style"],                # hiérarchie : d'abord la classe, puis le style
                  values="encours_meur",                          # la surface de chaque rectangle = l'encours
                  color="perf_1a_pct",                            # couleur selon la performance
                  color_continuous_scale="RdYlGn",                # rouge (faible) à vert (élevée)
                  color_continuous_midpoint=fonds["perf_1a_pct"].mean())   # le jaune correspond à la performance moyenne
fig2.update_layout(title="Encours par classe et par style (couleur = performance)")   # titre
fig2.show()                                                       # affiche la carte arborescente
```

</details>

# Module 8 : Analyse et visualisation des données clients

## Objectif

Comprendre **qui sont nos clients et où se trouve l'encours**. On enchaîne une démarche d'analyste : contrôler la qualité des données, décrire la répartition, étudier la distribution, croiser des segments, suivre l'évolution dans le temps, mesurer la concentration, puis assembler un **tableau de bord**.

Le tableau `clients` contient 2 000 clients : canal de distribution, encours détenu, âge (pour les personnes uniquement), profil de risque, ancienneté, nombre de souscriptions et date d'entrée.

### Exercice 8.1 : contrôler la qualité des données

1. Affichez `clients.head()` et `clients.describe()`.
2. Tracez en barres le nombre de valeurs manquantes par colonne. Pourquoi y en a-t-il dans `age` ?

<details><summary>Correction</summary>

```python
print(clients.head())                                             # les 5 premières lignes
print(clients.describe().round(0))                                # statistiques de base : moyenne, minimum, maximum...

manquants = clients.isna().sum()                                  # nombre de valeurs manquantes par colonne
fig, ax = plt.subplots(figsize=(7, 3.5))                          # figure
manquants.plot(kind="bar", color="tab:red", ax=ax)                # barres : une par colonne
ax.set_title("Valeurs manquantes par colonne")                    # titre
ax.set_ylabel("Nombre de valeurs manquantes")                     # unité
plt.xticks(rotation=30, ha="right")                               # incline les noms
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche
# L'âge manque pour les assureurs et les institutionnels : ce sont des personnes morales. Ce n'est pas une erreur
# de saisie mais une information absente par nature : il faut en tenir compte dans les graphiques sur l'âge.
```

</details>

### Exercice 8.2 : combien de clients, combien d'encours ?

Comparez, côte à côte :

1. le **nombre de clients par canal** (barres) ;
2. la **part de l'encours par canal** (anneau).

Que révèle la comparaison ?

<details><summary>Correction</summary>

```python
nb_clients = clients["canal"].value_counts()                      # nombre de clients par canal
encours_canal = clients.groupby("canal")["encours_eur"].sum().reindex(nb_clients.index)   # encours total par canal, même ordre

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))                 # deux graphiques côte à côte
barres = axes[0].bar(nb_clients.index, nb_clients.values, color="tab:blue")   # barres du nombre de clients
axes[0].bar_label(barres)                                         # valeur au-dessus de chaque barre
axes[0].set_title("Nombre de clients par canal")                  # titre de gauche
axes[0].tick_params(axis="x", rotation=25)                        # incline les noms des canaux

axes[1].pie(encours_canal, labels=encours_canal.index,            # anneau : une part par canal
            autopct="%1.0f%%", startangle=90,                     # pourcentage dans chaque part, départ en haut
            wedgeprops=dict(width=0.45, edgecolor="white"),       # anneau, contour blanc
            colors=sns.color_palette("Set2"))                     # palette douce
axes[1].set_title("Part de l'encours par canal")                  # titre de droite
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche
# Les particuliers (réseaux, épargne salariale) sont 90 % des clients mais détiennent environ 3 % de l'encours.
# 200 assureurs et institutionnels pèsent près de 97 % de l'encours : la clientèle et l'encours ne se répartissent pas pareil.
```

</details>

### Exercice 8.3 : la distribution des encours

1. Tracez l'histogramme de `encours_eur` en échelle normale. Est-il lisible ?
2. Refaites-le avec des intervalles réguliers en **échelle logarithmique** (`np.logspace`, `ax.set_xscale("log")`).
3. Tracez les boîtes à moustaches de l'encours par canal avec un axe vertical logarithmique.

<details><summary>Correction</summary>

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))                 # trois graphiques côte à côte

axes[0].hist(clients["encours_eur"], bins=50, color="tab:blue")   # histogramme en échelle normale
axes[0].set_title("Échelle normale : illisible")                  # quelques clients énormes écrasent tout le reste
axes[0].set_xlabel("Encours (EUR)")                               # unité

intervalles = np.logspace(np.log10(clients["encours_eur"].min()), # 50 intervalles dont la largeur grandit (échelle log)
                          np.log10(clients["encours_eur"].max()), 50)
axes[1].hist(clients["encours_eur"], bins=intervalles, color="tab:blue", edgecolor="white")   # histogramme avec ces intervalles
axes[1].set_xscale("log")                                         # axe horizontal en échelle logarithmique
axes[1].set_title("Échelle logarithmique : lisible")              # titre
axes[1].set_xlabel("Encours (EUR, échelle log)")                  # unité

sns.boxplot(data=clients, x="canal", y="encours_eur",             # boîtes à moustaches : une par canal
            hue="canal", legend=False, ax=axes[2])                # couleur par canal
axes[2].set_yscale("log")                                         # axe vertical en échelle logarithmique
axes[2].set_title("Encours par canal (échelle log)")              # titre
axes[2].set_xlabel("")                                            # pas de nom d'axe
axes[2].tick_params(axis="x", rotation=25)                        # incline les noms
plt.tight_layout()                                                # marges
plt.show()                                                        # affiche
# Les encours s'étalent sur plusieurs ordres de grandeur : l'échelle logarithmique est indispensable pour les voir.
```

</details>

### Exercice 8.4 : l'âge des clients selon leur profil de risque

Tracez un histogramme empilé de l'âge, coloré par profil de risque (`sns.histplot` avec `hue` et `multiple="stack"`). Les clients âgés sont-ils plus prudents ?

<details><summary>Correction</summary>

```python
fig, ax = plt.subplots(figsize=(9, 4.5))                          # figure
sns.histplot(data=clients, x="age", hue="profil_risque",          # histogramme de l'âge, une couleur par profil
             hue_order=["Prudent", "Équilibré", "Dynamique"],     # ordre logique des profils
             multiple="stack", bins=20, ax=ax)                    # empilé : les profils s'additionnent dans chaque intervalle
ax.set_title("Âge des clients par profil de risque")              # titre
ax.set_xlabel("Âge (ans)")                                        # axe horizontal
ax.set_ylabel("Nombre de clients")                                # axe vertical
plt.show()                                                        # affiche
# La part de « Prudent » augmente avec l'âge. Les personnes morales (sans âge) ne figurent pas sur ce graphique.
```

</details>

### Exercice 8.5 : la heatmap âge × profil

1. Découpez l'âge en tranches (`pd.cut` : 18-30, 31-40, 41-50, 51-60, 61-70, 70+).
2. Calculez l'encours moyen (en milliers d'euros) par profil de risque (lignes) et tranche d'âge (colonnes).
3. Tracez la heatmap annotée. Quel segment est le plus doté ?

<details><summary>Correction</summary>

```python
bornes = [17, 30, 40, 50, 60, 70, 100]                            # limites des tranches d'âge
etiquettes = ["18-30", "31-40", "41-50", "51-60", "61-70", "70+"] # noms des tranches
clients["tranche_age"] = pd.cut(clients["age"], bins=bornes, labels=etiquettes)   # range chaque client dans une tranche

croise = clients.pivot_table(index="profil_risque", columns="tranche_age",       # lignes = profils, colonnes = tranches d'âge
                             values="encours_eur", aggfunc="mean", observed=True) / 1000   # encours moyen en milliers d'euros
croise = croise.reindex(["Prudent", "Équilibré", "Dynamique"])    # remet les profils dans l'ordre logique

fig, ax = plt.subplots(figsize=(8, 3.8))                          # figure
sns.heatmap(croise, annot=True, fmt=".1f", cmap="YlGnBu",         # valeurs annotées, palette progressive
            cbar_kws={"label": "Encours moyen (k EUR)"}, ax=ax)   # barre de couleur
ax.set_title("Encours moyen par profil de risque et tranche d'âge")   # titre
ax.set_xlabel("Tranche d'âge")                                    # axe horizontal
ax.set_ylabel("Profil de risque")                                 # axe vertical
plt.show()                                                        # affiche
# Cette carte repère les segments les mieux dotés pour orienter l'action commerciale.
```

</details>

### Exercice 8.6 : l'arrivée des clients dans le temps

1. Comptez le nombre de nouveaux clients par mois (`resample("MS", on="date_entree").size()`).
2. Tracez les arrivées mensuelles en barres fines et le **cumul** en courbe sur un second axe.

<details><summary>Correction</summary>

```python
arrivees = clients.resample("MS", on="date_entree").size()        # nombre de nouveaux clients par mois (début de mois)
cumul = arrivees.cumsum()                                         # total cumulé de clients

fig, ax = plt.subplots(figsize=(11, 4.2))                         # figure
ax.bar(arrivees.index, arrivees.values, width=20, color="tab:blue", alpha=0.6)   # barres : arrivées de chaque mois
ax.set_ylabel("Nouveaux clients par mois", color="tab:blue")      # axe de gauche
ax2 = ax.twinx()                                                  # second axe vertical, à droite
ax2.plot(cumul.index, cumul.values, color="tab:red", linewidth=2) # courbe : nombre cumulé de clients
ax2.set_ylabel("Clients cumulés", color="tab:red")                # axe de droite
ax2.grid(False)                                                   # pas de grille sur le 2e axe
ax.set_title("Arrivée des clients dans le temps")                 # titre
plt.show()                                                        # affiche
```

</details>

### Exercice 8.7 : la concentration de l'encours (courbe de Pareto)

Quelle part de l'encours détiennent les 10 % de clients les plus riches ? Tracez la **courbe cumulée** : en abscisse le pourcentage de clients (des plus gros aux plus petits), en ordonnée le pourcentage cumulé de l'encours. Marquez le seuil de 80 % de l'encours.

<details><summary>Correction</summary>

```python
encours_trie = np.sort(clients["encours_eur"].to_numpy())[::-1]   # encours triés du plus gros au plus petit
part_cumulee = np.cumsum(encours_trie) / encours_trie.sum() * 100 # part cumulée de l'encours, en %
part_clients = np.arange(1, len(encours_trie) + 1) / len(encours_trie) * 100   # part cumulée des clients, en %

rang_80 = np.searchsorted(part_cumulee, 80)                       # nombre de clients nécessaires pour atteindre 80 % de l'encours
top10 = part_cumulee[int(len(encours_trie) * 0.10) - 1]           # part de l'encours détenue par les 10 % de clients les plus gros

fig, ax = plt.subplots(figsize=(8, 4.8))                          # figure
ax.plot(part_clients, part_cumulee, color="tab:blue", linewidth=2)   # courbe de concentration
ax.plot([0, 100], [0, 100], color="gray", linestyle="--", label="Répartition égale")   # diagonale : si tout le monde détenait pareil
ax.axhline(80, color="red", linestyle=":")                        # ligne horizontale à 80 % de l'encours
ax.axvline(part_clients[rang_80], color="red", linestyle=":",     # ligne verticale au nombre de clients correspondant
           label=f"{part_clients[rang_80]:.0f} % des clients = 80 % de l'encours")
ax.set_xlabel("Part des clients (des plus gros aux plus petits, %)")   # axe horizontal
ax.set_ylabel("Part cumulée de l'encours (%)")                    # axe vertical
ax.set_title("Concentration de l'encours")                        # titre
ax.legend(loc="lower right")                                      # légende
plt.show()                                                        # affiche
print(f"Les 10 % de clients les plus gros détiennent {top10:.0f} % de l'encours.")
# Plus la courbe s'éloigne de la diagonale, plus l'encours est concentré : c'est un risque de dépendance à quelques clients.
```

</details>

### Exercice 8.8 : le tableau de bord clients

Assemblez 6 graphiques dans une grille 2 × 3 (`plt.subplots(2, 3)`) et enregistrez-la en image (`fig.savefig`) :

1. nombre de clients par canal (barres) ; 2. part de l'encours par canal (anneau) ; 3. distribution des encours (histogramme log) ;
4. encours moyen par profil et tranche d'âge (heatmap) ; 5. arrivées mensuelles (courbe) ; 6. concentration (Pareto).

<details><summary>Correction</summary>

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 9))                   # grille de 2 lignes et 3 colonnes de graphiques

axes[0, 0].bar(nb_clients.index, nb_clients.values, color="tab:blue")           # (ligne 0, colonne 0) : barres
axes[0, 0].set_title("Clients par canal")                                       # titre du panneau
axes[0, 0].tick_params(axis="x", rotation=25)                                   # incline les noms

axes[0, 1].pie(encours_canal, labels=encours_canal.index, autopct="%1.0f%%",    # (0, 1) : anneau de l'encours
               startangle=90, wedgeprops=dict(width=0.45, edgecolor="white"), colors=sns.color_palette("Set2"))
axes[0, 1].set_title("Part de l'encours")                                       # titre

axes[0, 2].hist(clients["encours_eur"], bins=intervalles, color="tab:blue", edgecolor="white")   # (0, 2) : histogramme
axes[0, 2].set_xscale("log")                                                    # échelle logarithmique
axes[0, 2].set_title("Distribution des encours (log)")                          # titre

sns.heatmap(croise, annot=True, fmt=".0f", cmap="YlGnBu", cbar=False, ax=axes[1, 0])   # (1, 0) : heatmap sans barre de couleur
axes[1, 0].set_title("Encours moyen (k EUR)")                                   # titre
axes[1, 0].set_xlabel("")                                                       # pas de nom d'axe
axes[1, 0].set_ylabel("")                                                       # pas de nom d'axe

axes[1, 1].plot(cumul.index, cumul.values, color="tab:red", linewidth=2)        # (1, 1) : courbe du cumul de clients
axes[1, 1].set_title("Clients cumulés")                                         # titre

axes[1, 2].plot(part_clients, part_cumulee, color="tab:blue", linewidth=2)      # (1, 2) : courbe de concentration
axes[1, 2].plot([0, 100], [0, 100], color="gray", linestyle="--")               # diagonale d'égalité
axes[1, 2].set_title("Concentration de l'encours")                              # titre

fig.suptitle("Tableau de bord clients", fontsize=16, fontweight="bold")         # grand titre commun
plt.tight_layout()                                                              # ajuste les marges pour éviter les chevauchements
fig.savefig("tableau_de_bord_clients.png", dpi=150, bbox_inches="tight")        # enregistre l'image (150 points par pouce)
plt.show()                                                                      # affiche
```

</details>

## À retenir (module 8)

- Une analyse client suit une **démarche** : qualité des données, répartition, distribution, croisement de segments, évolution, concentration.
- Comparer **le nombre de clients et l'encours** révèle souvent une forte concentration.
- Utiliser l'**échelle logarithmique** pour des montants qui s'étalent sur plusieurs ordres de grandeur.
- Un **tableau de bord** réunit les graphiques clés sur une page exportable.

# Module 9 : Autres graphiques utiles *(types ajoutés)*

Trois graphiques souvent demandés en gestion d'actifs, sur le même type de données.

### Exercice 9.1 : l'aire empilée, évolution de la composition de l'encours clients

Tracez l'**encours cumulé des clients** par canal au fil du temps, en aires empilées (`ax.stackplot`). Que voit-on sur la composition ?

<details><summary>Correction</summary>

```python
mensuel = (clients.assign(mois=clients["date_entree"].dt.to_period("M").dt.to_timestamp())   # mois d'entrée de chaque client
                  .groupby(["mois", "canal"])["encours_eur"].sum()                           # encours entré chaque mois, par canal
                  .unstack(fill_value=0)                                                     # un tableau : mois en lignes, canaux en colonnes
                  .cumsum() / 1e6)                                                           # cumul dans le temps, en millions d'euros

fig, ax = plt.subplots(figsize=(11, 4.5))                         # figure
ax.stackplot(mensuel.index, mensuel.T.values,                     # aires empilées : une couche par canal
             labels=mensuel.columns,                              # nom de chaque couche pour la légende
             colors=sns.color_palette("Set2", len(mensuel.columns)))   # couleurs
ax.set_title("Encours cumulé des clients par canal")              # titre
ax.set_ylabel("Encours cumulé (M EUR)")                           # unité
ax.legend(loc="upper left")                                       # légende
plt.show()                                                        # affiche
# La hauteur totale montre la croissance de l'encours ; l'épaisseur de chaque couche montre le poids de chaque canal.
```

</details>

### Exercice 9.2 : le graphique en cascade (waterfall), variation d'encours

Expliquez comment l'encours d'un fonds passe de **100 Md EUR** en début d'année à sa valeur finale : + 18 de souscriptions, - 12 de rachats, + 7 d'effet de marché. Tracez-le en cascade : chaque barre démarre là où la précédente s'arrête.

<details><summary>Correction</summary>

```python
etapes = ["Encours début", "Souscriptions", "Rachats", "Effet de marché", "Encours fin"]   # les libellés
variations = [100, 18, -12, 7]                                    # valeur de départ puis les variations
fin = sum(variations)                                             # encours final : 113

departs = [0]                                                     # la 1re barre part de 0
cumul_courant = variations[0]                                     # niveau atteint après chaque étape
for v in variations[1:]:                                          # pour chaque variation...
    departs.append(cumul_courant if v >= 0 else cumul_courant + v)   # ...bas de la barre : le niveau actuel (hausse) ou le niveau après la baisse
    cumul_courant += v                                            # on met à jour le niveau
departs.append(0)                                                 # la dernière barre (total) repart de 0
hauteurs = [variations[0]] + [abs(v) for v in variations[1:]] + [fin]   # hauteur de chaque barre
couleurs = ["tab:blue"] + ["tab:green" if v >= 0 else "tab:red" for v in variations[1:]] + ["tab:blue"]   # vert = hausse, rouge = baisse

fig, ax = plt.subplots(figsize=(9, 4.5))                          # figure
barres = ax.bar(etapes, hauteurs, bottom=departs, color=couleurs) # barres posées à la bonne hauteur grâce à bottom
for barre, v in zip(barres, variations + [fin]):                  # on écrit la valeur au-dessus de chaque barre
    ax.text(barre.get_x() + barre.get_width() / 2,                # position horizontale : le milieu de la barre
            barre.get_y() + barre.get_height() + 1,               # position verticale : juste au-dessus
            f"{v:+.0f}" if v != fin and v != variations[0] else f"{v:.0f}", ha="center")   # texte, avec le signe pour les variations
ax.set_ylim(80, 130)                                              # zoom sur la zone utile (attention : axe tronqué, à signaler)
ax.set_title("Variation de l'encours sur l'année (Md EUR)")       # titre
ax.set_ylabel("Encours (Md EUR)")                                 # unité
plt.show()                                                        # affiche
# Attention : l'axe vertical est tronqué à 80 pour rendre les variations visibles ; sinon elles seraient écrasées.
# Un axe tronqué doit toujours être signalé.
```

</details>

### Exercice 9.3 : le radar, comparer des fonds sur plusieurs critères

Comparez 3 fonds sur 5 critères notés de 0 à 10 (performance, faible risque, faibles frais, ESG, liquidité) avec un graphique radar.

<details><summary>Correction</summary>

```python
criteres = ["Performance", "Faible risque", "Faibles frais", "ESG", "Liquidité"]   # les 5 axes du radar
notes = {"Fonds Actions": [8, 3, 5, 6, 7],                        # notes de 0 à 10 pour chaque fonds (valeurs fictives)
         "Fonds Diversifié": [6, 6, 6, 7, 7],
         "Fonds Monétaire": [2, 10, 9, 5, 10]}

angles = np.linspace(0, 2 * np.pi, len(criteres), endpoint=False).tolist()   # un angle par critère, répartis sur le cercle
angles += angles[:1]                                              # on répète le 1er angle pour fermer le polygone

fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})   # zone de dessin en coordonnées polaires (un cercle)
for nom, valeurs_fonds in notes.items():                          # un polygone par fonds
    pts = valeurs_fonds + valeurs_fonds[:1]                       # on répète la 1re valeur pour fermer le polygone
    ax.plot(angles, pts, linewidth=2, label=nom)                  # trace le contour
    ax.fill(angles, pts, alpha=0.12)                              # colore l'intérieur, transparent
ax.set_xticks(angles[:-1])                                        # place les repères sur les axes
ax.set_xticklabels(criteres)                                      # écrit le nom de chaque critère
ax.set_ylim(0, 10)                                                # échelle commune de 0 à 10
ax.set_title("Profil multi-critères des fonds", y=1.1)            # titre, un peu remonté
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))          # légende décalée à droite
plt.show()                                                        # affiche
# Un radar donne une impression globale du profil, mais ne se lit pas précisément : à réserver à 3 ou 4 fonds au maximum.
```

</details>

# Module 10 : Mini-projet, bilan et QCM

## Les règles d'or d'un bon graphique

| Règle | Pourquoi |
|---|---|
| **Un message par graphique** | le titre devrait dire ce qu'il faut retenir |
| **Titre, axes, unités, légende** | un graphique sans unité est ininterprétable |
| **Le bon type de graphique** | courbe pour le temps, barres pour comparer, histogramme pour la distribution |
| **Couleurs sobres et accessibles** | éviter rouge/vert seul (daltonisme) ; sens des couleurs cohérent (rouge = baisse) |
| **Axes honnêtes** | partir de zéro pour les barres ; signaler tout axe tronqué ou logarithmique |
| **Éviter la décoration** | 3D inutile, effets d'ombre, trop de couleurs |
| **Lisible en projection** | police assez grande, pas plus de 5 courbes |

## Mini-projet : la revue mensuelle

**Contexte** : votre responsable vous demande une page de synthèse pour la revue mensuelle de l'équipe de gestion.

**À réaliser** : une **grille 2 × 3** enregistrée en image (`revue_mensuelle.png`) avec :

1. les **courbes** en base 100 du fonds actions, du fonds diversifié et de l'indice ;
2. une **heatmap** de corrélation des 5 séries ;
3. un **anneau** de l'encours des fonds par classe d'actifs ;
4. un **histogramme** des rendements quotidiens du fonds actions avec le seuil des 5 % pires jours ;
5. un **graphique à bulles** risque / rendement (taille = encours, couleur = classe d'actifs) ;
6. des **barres** de l'encours moyen des clients par canal (échelle logarithmique).

Puis rédigez **3 lignes** de commentaire pour la revue : un constat sur la performance, un sur le risque, un sur la clientèle.

**Grille** : choix du type de graphique /6, lisibilité (titres, axes, unités, légendes) /6, qualité de l'assemblage et de l'export /4, commentaire /4.

### Mini-projet

Réalisez la grille 2 × 3 et le commentaire.

<details><summary>Correction</summary>

```python
fig, axes = plt.subplots(2, 3, figsize=(19, 10))                  # grille 2 x 3

# (0, 0) courbes en base 100
for nom, style in [("Fonds Actions", "-"), ("Fonds Diversifié", "-"), ("Indice Europe", "--")]:   # 3 séries, l'indice en pointillés
    axes[0, 0].plot(vl.index, vl[nom], linestyle=style, label=nom)                                # trace chaque courbe
axes[0, 0].set_title("VL en base 100")                            # titre du panneau
axes[0, 0].legend()                                               # légende

# (0, 1) heatmap de corrélation
sns.heatmap(rendements.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,   # corrélation annotée
            cbar=False, ax=axes[0, 1])                            # sans barre de couleur (échelle évidente)
axes[0, 1].set_title("Corrélation des rendements")                # titre
axes[0, 1].tick_params(axis="x", rotation=30)                     # incline les noms

# (0, 2) anneau de l'encours par classe d'actifs
encours_par_classe = fonds.groupby("classe_actifs")["encours_meur"].sum()   # encours par classe
axes[0, 2].pie(encours_par_classe, labels=encours_par_classe.index, autopct="%1.0f%%", startangle=90,
               wedgeprops=dict(width=0.45, edgecolor="white"), colors=sns.color_palette("Set2"))
axes[0, 2].set_title("Encours par classe d'actifs")               # titre

# (1, 0) histogramme des rendements avec le seuil des 5 % pires jours
rend_actions = rendements["Fonds Actions"] * 100                  # rendements en %
axes[1, 0].hist(rend_actions, bins=40, color="tab:blue", edgecolor="white")   # histogramme
axes[1, 0].axvline(rend_actions.quantile(0.05), color="red", linestyle="--",
                   label=f"5 % pires jours : {rend_actions.quantile(0.05):.2f} %")   # seuil des 5 % pires jours
axes[1, 0].set_title("Rendements quotidiens du fonds actions")    # titre
axes[1, 0].set_xlabel("Rendement quotidien (%)")                  # axe horizontal
axes[1, 0].legend()                                               # légende

# (1, 1) bulles risque / rendement
sns.scatterplot(data=fonds, x="volatilite_pct", y="perf_1a_pct", hue="classe_actifs", size="encours_meur",
                sizes=(30, 400), alpha=0.7, legend=False, ax=axes[1, 1])   # bulles, légende retirée pour gagner de la place
axes[1, 1].set_title("Risque / rendement (taille = encours)")     # titre
axes[1, 1].set_xlabel("Volatilité (%)")                           # axe horizontal
axes[1, 1].set_ylabel("Performance 1 an (%)")                     # axe vertical

# (1, 2) encours moyen des clients par canal, échelle logarithmique
moyen_canal = clients.groupby("canal")["encours_eur"].mean().sort_values()   # encours moyen par canal, trié
axes[1, 2].barh(moyen_canal.index, moyen_canal.values, color="tab:blue")     # barres horizontales
axes[1, 2].set_xscale("log")                                      # échelle logarithmique (écarts de plusieurs ordres de grandeur)
axes[1, 2].set_title("Encours moyen des clients (échelle log)")   # titre
axes[1, 2].set_xlabel("EUR (échelle logarithmique)")              # unité

fig.suptitle("Revue mensuelle de l'équipe de gestion", fontsize=17, fontweight="bold")   # grand titre
plt.tight_layout()                                                # marges
fig.savefig("revue_mensuelle.png", dpi=150, bbox_inches="tight")  # export en image
plt.show()                                                        # affiche
# Commentaire : performance : le fonds actions suit l'indice mais amplifie sa baisse pendant le stress (corrélation très élevée).
# Risque : les 5 % pires jours du fonds actions sont à -1,7 % ou pire ; les obligations et le monétaire diversifient bien.
# Clientèle : l'encours moyen d'un assureur ou d'un institutionnel est des centaines de fois celui d'un particulier : l'encours
# est concentré sur très peu de clients.
```

</details>

## QCM de validation

1. Quel graphique choisir pour suivre la VL d'un fonds dans le temps ? a) camembert b) courbe c) boîte à moustaches d) radar
2. Pour comparer l'encours de 8 classes d'actifs avec précision : a) camembert b) barres c) 3D d) courbe
3. Que montre un histogramme ? a) l'évolution dans le temps b) la répartition des valeurs par intervalles c) la corrélation entre deux variables d) la part de chaque composante
4. Dans une boîte à moustaches, le trait au milieu de la boîte est : a) la moyenne b) la médiane c) le maximum d) l'écart-type
5. Un camembert est approprié lorsque : a) il y a plus de 10 parts b) on veut montrer les parts d'un tout, avec peu de catégories c) on compare l'évolution dans le temps d) on affiche des corrélations
6. Pour une matrice de corrélation, quelle palette choisir ? a) progressive de clair à foncé b) divergente centrée sur 0 c) une seule couleur d) aléatoire
7. Pourquoi utiliser l'échelle logarithmique pour l'encours des clients ? a) pour faire joli b) pour lire des valeurs qui s'étalent sur plusieurs ordres de grandeur c) pour supprimer les valeurs extrêmes d) pour trier
8. Quel est le défaut principal d'un graphique 3D fixe ? a) il est trop coloré b) la perspective déforme les distances et masque des points c) il ne gère pas les dates d) il est lent
9. Un graphique à bulles permet de représenter : a) deux variables seulement b) trois variables ou plus (position, taille, couleur) c) uniquement le temps d) une seule variable
10. Que fait `fig.savefig("graphique.png")` ? a) affiche le graphique b) enregistre le graphique dans un fichier image c) supprime le graphique d) change la couleur

**Corrigé** : 1-b, 2-b, 3-b, 4-b, 5-b, 6-b, 7-b, 8-b, 9-b, 10-b.

## Pour aller plus loin

- **Plotly** et **Dash** : tableaux de bord interactifs et partageables.
- **Altair** : graphiques déclaratifs.
- **Cartes** : visualiser des données géographiques (clients par région).
- Thèmes personnalisés : charte graphique de l'entreprise (couleurs, polices).
- Exporter en **PDF** pour les comités.
