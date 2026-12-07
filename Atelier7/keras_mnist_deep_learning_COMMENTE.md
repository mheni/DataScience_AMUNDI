> **Notebook Keras commenté, version corrigée du TP MNIST.** Il reprend le TP fourni (réseau `Dense` sur MNIST) en **expliquant chaque étape** : convertir l'image en vecteur, entraîner, évaluer et prédire. Trois corrections par rapport au notebook d'origine :
> 1. les données brutes sont **conservées** et les versions préparées créées dans d'autres variables : relancer une cellule ne casse plus rien (le notebook d'origine s'entraînait à 11 % d'accuracy, niveau du hasard, après des préparations répétées) ;
> 2. la validation utilise `validation_split` au lieu du jeu de test, qui reste réservé à l'évaluation finale ;
> 3. les erreurs sont affichées dans **une seule figure** (10 erreurs) au lieu d'une boucle de centaines de graphiques, et on prédit **tout le jeu de test en une seule fois**.

# Deep learning avec Keras : reconnaître des chiffres manuscrits (notebook commenté)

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
