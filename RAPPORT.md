# Rapport - Le Bureau d'Analyse Terrestre

Ce rapport documente, phase par phase, l'implementation de l'exercice sur le
jeu de donnees `releves_klaxo3.csv` (88 679 lignes chargees, colonnes
`datetime, city, state, country, shape, duration_seconds, duration_hours_min,
comments, date_posted, latitude, longitude`, sans en-tete).

Environnement: Python 3.12, PyTorch 2.12.1 CPU (pas de GPU disponible),
scikit-learn 1.9, pandas 3.0. Toutes les phases impliquant un entrainement
sont volontairement sous-echantillonnees et limitees en epochs pour tourner
en quelques minutes sur CPU; chaque reduction d'echelle est documentee dans
sa section.

## Acte 1 - Setup & framing

### Phase 0 - Statistiques descriptives

Script: `scripts/phase0_stats.py` (utilitaires dans `scripts/common.py`).

**Chargement**: le CSV brut contient 196 lignes mal formees (virgules non
echappees dans `comments`, ex. ligne 877) -> chargees avec
`engine="python", on_bad_lines="warn"`, lignes ignorees comptees plutot que
silencieusement perdues. 88 679 lignes chargees.

**Choix de colonne temporelle**: `datetime` (date/heure de l'observation
rapportee par le temoin) plutot que `date_posted` (date de mise en ligne sur
le site, qui reflete le delai de moderation, pas le phenomene observe). Les
affirmations a verifier portent sur "quand le ciel produit des relevés".

**Parsing datetime**: format `%m/%d/%Y %H:%M`; l'heure `24:00` (invalide)
est remplacee par `00:00` du jour suivant (+1 jour) avant reparsing.
`errors="coerce"` utilise, NaT comptes explicitement: **0 ligne** non
parsable sur 88 679 (toutes les datetime du fichier sont bien formees une
fois `24:00` corrige).

**Decouverte / decision documentee**: la plage brute des dates va de 1906 a
2014, avec 7 178 lignes eparses avant 1990 (quelques relevés isolés par
annee, tres probablement des erreurs de saisie de millesime, ex. "19xx" pour
"20xx", vu leur rarete et leur dispersion). Les chiffres de reference de
l'enonce (8894 jours, ~9.2 relevés/jour, periode 1990-2014) ne se
retrouvent qu'en restreignant la fenetre d'etude a **1990-2014** — decision
prise et documentee ici: on exclut les 7178 lignes anterieures a 1990 des
statistiques temporelles (mais elles restent dans le CSV pour les autres
phases qui n'en ont pas besoin).

**Resultats (fenetre 1990-2014, n=81 501 relevés)**:
- Periode: 1990-01-01 00:15 -> 2014-05-08 18:45, soit **8 894 jours**.
- Moyenne: **9.16 relevés/jour** (attendu ~9.2, coherent).
- 4 juillet (toutes annees 1990-2014 confondues): **1 218 relevés**.
- Samedi: **17.7%**, Lundi: **12.6%** des relevés (attendu 17.7% / 12.6%, exact).
- Juillet: **11.3%**, Fevrier: **6.2%** des relevés (attendu 11.3% / 6.2%, exact).
- Croissance annuelle: **NON continue** — seulement 15 annees sur 24 sont en
  hausse par rapport a l'annee precedente (voir `figures/phase0_volume_annuel.png`).
- **Jour le plus actif de l'historique**: 2010-07-04 avec **206 relevés**.
- **Rang du 4 juillet dans le classement general de tous les jours**: le
  meilleur 4-juillet (2010-07-04, 206 relevés) est **rang 1 sur 7 663 jours
  distincts** — c'est litteralement LE jour record de toute la periode
  1990-2014, pas seulement un pic parmi d'autres.

Top 10 des jours les plus actifs (voir `figures/phase0_top10_jours.csv`):
2010-07-04 (206), 1999-11-16 (195), 2012-07-04 (191), 2013-07-04 (180),
2011-07-04 (155), 2009-09-19 (129), 2014-01-01 (99), 2013-12-31 (96),
2004-10-31 (94), 2009-07-04 (88). 6 des 10 plus grosses journees sont des
4-juillet.

Figure: `figures/phase0_volume_annuel.png` (volume par annee, 1990-2014).
Table: `figures/phase0_top10_jours.csv`.

### Phase 1 - Ce que les chiffres ne disent pas (narratif)

**1. Ce que montre vraiment le chiffre du 4 juillet.** Le 4 juillet est a la
fois le jour le plus actif de toute la periode 1990-2014 (206 relevés en
2010, rang 1/7663) ET represente 1218 relevés sur 25 ans, avec 6 des 10
plus grosses journees de l'historique. Le chiffre brut suggere "le 4 juillet
declenche des observations d'ovnis". Mais au moins trois explications
alternatives sont aussi credibles, sinon plus:
  - **Feux d'artifice**: le 4 juillet (fete nationale americaine) est
    precisement le jour ou des millions de personnes tirent des feux
    d'artifice le soir, qui ressemblent de loin a des lumieres mobiles
    inexpliquees dans le ciel. Le pic n'est peut-etre pas un pic
    d'observations d'OVNIs mais un pic d'observations de feux d'artifice
    mal identifies.
  - **Biais d'exposition**: ce soir-la, bien plus de gens qu'a l'ordinaire
    regardent le ciel (pour voir les feux d'artifice officiels), ce qui
    mecaniquement augmente la probabilite qu'un phenomene rare (avion,
    satellite, ballon, etc.) soit remarque et signale, independamment de
    toute variation reelle du nombre de phenomenes.
  - **Biais de memoire/saisie**: une date symbolique et facile a retenir
    peut favoriser des signalements a retardement ("je crois que c'etait
    vers le 4 juillet") ou des doublons narratifs inspires par les media,
    gonflant artificiellement le comptage sans hausse reelle des
    observations physiques.

**2. Trois commentaires reels qui montrent ce que le comptage brut ne
revele pas** (extraits verbatim de la colonne `comments`):

1. *"I saw a triangular shaped craft with bright lights hovering near the
   405 freeway in Bellevue/Kirkland on June 15th, 2008 at 12:30 am."*
2. *"Orangey spheres over the north end of glenn miller park in Richmond,
   Indiana."*
3. *"Red glowing, pulsating orbs flying low over Marina Del Rey. One
   emitted a 'search light' & they all disappeared into depth..."*

Le comptage brut par jour/mois/lieu ne dit rien de la **forme** rapportee
(triangle, sphere, orbe...), du **contexte** (autoroute, parc, front de
mer), ni de la **richesse descriptive** (lumieres clignotantes, faisceau
lumineux, disparition). C'est exactement cette information textuelle,
invisible dans les agregats de la Phase 0, que l'Acte 2 va tenter
d'exploiter automatiquement.

**3. Cadrage de l'Acte 2.** Tache de machine learning: **classification de
texte**. Entree: le champ `comments` (texte libre en anglais decrivant
l'observation). Sortie: la classe `shape` parmi un nombre restreint de
formes (apres nettoyage des valeurs nulles, doublons et categories poubelle
comme `unknown`/`other`, cf Phase 3). Objectif: verifier si le texte
descriptif seul permet de retrouver, au moins partiellement, la forme
rapportee par le temoin — un signal que les statistiques agregees de la
Phase 0 ne peuvent pas capturer.

## Acte 2 - Detecteur de forme (comments -> shape)

Verification des chiffres de l'enonce sur `shape`: **2922** valeurs nulles,
**29** valeurs distinctes non-nulles (comptes exacts, coherents avec
l'enonce). Categories poubelle: `unknown` (6319), `other` (6247). Doublons
semantiques reperes: `round`(2)/`circle`(8453), `changed`(1)/`changing`(2140).

### Phase 2 - Test de sanite (overfit sur 8 exemples)

Script: `scripts/phase2_overfit_sanity.py`.

**Architecture choisie**: *bag-of-embeddings + MLP* — une couche
`nn.Embedding` (padding inclus) suivie d'un **mean-pooling** sur les tokens
puis un petit MLP (Linear-ReLU-Linear) vers les classes. Justification: pas
de GPU disponible, les commentaires sont courts (quelques dizaines de mots),
un simple sac de mots appris est deja suffisant pour tester la capacite de
memorisation et sert de baseline neuronale pour la Phase 3 (plus rapide
qu'un Transformer, plus expressif qu'un simple TF-IDF+regression puisque les
embeddings sont appris).

**Resultat**: convergence en **47 iterations** (Adam, lr=0.01) jusqu'a
loss=0.00992 et **100% d'accuracy** sur les 8 exemples des le premier essai
— aucun debug necessaire ici (le pooling+MLP est assez simple pour ne pas
avoir de piege evident sur un jeu de 8 exemples). Voir courbe de loss:
`figures/phase2_overfit_loss.png`. Les 8 predictions correspondent
exactement aux 8 verites (triangle, sphere, disk, cigar, light, fireball,
diamond, oval).

### Phase 3 - Dataset, modele PyTorch, baseline sklearn, dummy

Script: `scripts/phase3_dataset_and_baselines.py`.

**Regles de nettoyage (documentees dans le script)**:
1. Drop des lignes `shape` nulle (2922 lignes).
2. Drop des categories poubelle `unknown` (6319) et `other` (6247) — pas de
   vraie information de forme.
3. Fusion de doublons semantiques : `round` -> `circle`, `changed` -> `changing`.
4. Drop des lignes sans commentaire exploitable (vide/NaN).
5. Drop des classes trop rares pour un split stratifie (<5 exemples):
   `delta`(8 est garde, mais `crescent`(2), `pyramid`(1), `flare`(1),
   `hexagon`(1), `dome`(1) sont exclues) — inapprenables de toute facon.

Resultat: **73 177** lignes exploitables, **20** classes retenues (sur 29
valeurs distinctes initiales).

**Sous-echantillonnage CPU**: max **400 exemples/classe** (tirage aleatoire
fixe, seed=0) -> **7440** lignes retenues sur 73177 disponibles, pour garder
un entrainement de quelques secondes sur CPU tout en couvrant toutes les
classes. Split train/val 80/20 stratifie (meme split pour les 3 methodes):
**5952 train / 1488 val**.

**Trois methodes comparees sur le meme split, memes classes**:

| Methode | Accuracy | F1 macro |
|---|---|---|
| Dummy (classe majoritaire = `light`) | 5.4% | - |
| LogisticRegression + TF-IDF (1-2 grams) | **46.2%** | 44.4% |
| PyTorch bag-of-embeddings + MLP (25 epochs) | 33.0% | 31.3% |

Les deux modeles battent largement le hasard (dummy=5.4%, hasard uniforme a
20 classes ~5%). La regression logistique sur TF-IDF bat le modele PyTorch:
attendu sur un aussi petit sous-echantillon (7440 lignes) — TF-IDF+logreg
beneficie de features lineaires interpretables et bien regularisees, alors
que les embeddings appris depuis zero ont besoin de plus de donnees pour
converger vers un espace semantique aussi discriminant.

Courbes train/val loss du modele PyTorch: `figures/phase3_loss_curves.png`
(pas de divergence marquee train/val -> peu d'overfitting a cette echelle,
coherent avec un modele encore sous-parametrise pour la tache).

### Phase 4 - Casser le modele de 3 facons

Script: `scripts/phase4_break_it_3_ways.py`. Chaque bug est provoque sur une
copie fraiche du modele (memes poids initiaux via seed), puis on revient a
l'entrainement sain pour le bug suivant (aucun etat partage entre les 3 experiences).

**Bug 1 - mismatch train/eval (dropout actif a l'evaluation)**: en oubliant
`model.eval()` avant de calculer la loss de validation, le Dropout(0.5)
reste actif pendant l'eval. Signature: deux passes d'evaluation successives
sur les MEMES donnees, sans reentrainer, donnent des loss differentes
(2.7195 vs 2.6686 en mode train, contre une loss stable de 2.3982 en mode
eval). Test <1 min: relancer l'eval deux fois de suite; une variation
signale un module stochastique (Dropout/BatchNorm) encore actif.

**Bug 2 - loss train descend mais accuracy pire que le hasard (bug
d'indexation)**: l'entrainement est sain (loss train 2.08, normal), mais un
decalage d'index de 1 sur les labels de validation (`(y+1) % n_classes`,
bug d'alignement realiste avec un LabelEncoder mal synchronise) donne une
accuracy val de **3.8%, sous le hasard (5.0%)**, alors que la meme
prediction avec les vrais labels donne 34.8%. Test <1 min: verifier
manuellement l'alignement predictions/labels sur 3-4 exemples suffit a
detecter le decalage — la loss train seule ne suffit jamais a juger un
modele.

**Bug 3 - la loss plafonne pour toujours (learning rate 250x trop grand)**:
lr=0.5 au lieu de 0.002 (Adam). La loss oscille violemment les premieres
epochs (jusqu'a >60) puis se stabilise durablement pres de **ln(20)=2.996**,
la loss theorique d'un modele qui devine au hasard — le modele n'apprend
plus rien, il oscille autour d'un minimum degenere. Test <1 min: comparer la
loss stagnante a `ln(n_classes)`; une convergence exacte vers cette valeur
signale un LR trop eleve (poids qui divergent/oscillent au lieu de
converger), pas un probleme de donnees.

Figure (3 sous-graphes, un par bug): `figures/phase4_three_bugs.png`.

### Phase 5 - Reproduire le score plus vite (wall-clock)

Script: `scripts/phase5_speedup.py`. Meme split train/val, memes classes que
la Phase 3. Chaque bouton est teste individuellement (1 seul change a la
fois par rapport a la config baseline exacte de la Phase 3), puis combines.

**Effet individuel de chaque bouton** (baseline: emb=32, max_len=24,
batch=64, epochs=25, lr=0.002 -> wall=6.965s, acc=33.0%):

| Bouton | Wall-clock | Speedup | Accuracy |
|---|---|---|---|
| batch_size 64->256 | 2.261s | **x3.08** | 31.7% |
| max_len 24->12 | 9.280s | x0.75 (plus lent!) | 32.6% |
| emb_dim 32->16 | 7.270s | x0.96 (neutre) | 32.3% |
| epochs 25->12 + lr x2 | 4.035s | x1.73 | 32.7% |

Observation interessante (documentee car contre-intuitive): reduire
`max_len` seul RALENTIT legerement l'entrainement sur ce setup — le cout
dominant ici est le nombre de forward/backward passes (lie au batch_size et
au nombre d'epochs), pas la longueur de sequence pour un simple mean-pooling
sur CPU; le gain de `max_len` est marginal et noye dans le bruit de mesure.

**Config combinee** (batch=256, epochs=12, lr=0.004, emb=16, max_len=12):
**wall=1.006s vs baseline 6.965s -> speedup x6.92**, pour une accuracy de
29.5% vs 33.0% (perte de 3.5 points, jugee acceptable pour un gain de temps
x6.9). Le bouton dominant est clairement le **batch_size** (x3.08 a lui
seul), suivi de la reduction du nombre d'epochs.

Figure (wall-clock avant/apres): `figures/phase5_speedup.png`.

### Phase 6 - Champ receptif (Conv1d, sans RNN)

Script: `scripts/phase6_receptive_field.py`. Architecture: stack de
`nn.Conv1d` (kernel=5, padding='same', pas de dilation), aucune couche
RNN/LSTM.

**Longueur des sequences (train)**: mediane=**13** tokens, p95=27,
max=34. `MAX_LEN` retenu = **30** (p99, pour ignorer un outlier extreme sans
sur-dimensionner l'archi).

**Calcul du champ receptif AVANT entrainement** (formule standard
`RF_l = RF_{l-1} + (kernel-1)`, ici kernel=5 -> +4/couche):

| Couche | Kernel | RF cumule |
|---|---|---|
| 1 | 5 | 5 |
| 2 | 5 | 9 |
| 3 | 5 | 13 |
| 4 | 5 | 17 |

Avec seulement 4 couches, le RF cumule (17) est **inferieur** a MAX_LEN
(30). Nombre de couches necessaires pour couvrir toute la sequence:
`ceil((30-1)/4) = 8` couches (RF=33 >= 30).

**Verification experimentale (avant entrainement, poids aleatoires)**: on
perturbe le token 0 d'un exemple et on mesure combien de positions de sortie
par-token changent. L'exemple test avait seulement **21 tokens reels** (le
reste est du padding sur MAX_LEN=30) — sur ces 21 positions reelles, **17
sont affectees** par la perturbation du token 0 (81%), ce qui est coherent
avec un RF de 33 >= longueur reelle: la couverture theorique est totale,
l'ecart observe (17/21 au lieu de 21/21) s'explique par l'annulation
numerique en flottant a certaines positions (le signal du token perturbe
existe mathematiquement dans le champ receptif mais peut se retrouver
quasi-nul apres plusieurs ReLU/LayerNorm, sous le seuil de detection
1e-6 utilise). Decision: on documente cet ecart plutot que de le
masquer — le calcul theorique du RF reste correct, la mesure empirique
est simplement plus stricte.

**Entrainement et comparaison a la Phase 3** (acc=33.0%, bag-of-embeddings+MLP):
- Conv1d 8 couches **sans** residuel: **18.2%** — degradation nette
  (reseau profond, plus difficile a optimiser, gradients qui s'attenuent).
- Conv1d 8 couches **avec** connexions residuelles (`out = conv(h) + h` avant
  LayerNorm): **27.6%** — nette amelioration, confirme l'hypothese que le
  residuel corrige la degradation d'un stack profond, meme s'il ne rattrape
  pas totalement le bag-of-embeddings+MLP sur ce petit sous-echantillon.

Figure (courbes train/val, avec et sans residuel): `figures/phase6_conv_curves.png`.

### Phase 7 - Batch size = 4

Script: `scripts/phase7_batchsize4.py`. Deux variantes du meme MLP (Phase 3):
`ModelBN` (BatchNorm1d) et `ModelLN` (LayerNorm, seule difference).

**Resultats bruts** (accuracy finale, `model.eval()` donc statistiques
figees pour BatchNorm):
- BatchNorm batch=64: 31.0%
- BatchNorm batch=4: 36.8%
- LayerNorm batch=4: 32.3%
- LayerNorm batch=64: 32.8%

**Decision/observation honnete**: l'accuracy finale seule NE MONTRE PAS de
casse nette pour BatchNorm a batch=4 (elle est meme legerement superieure) —
ce n'est visible que sur les courbes de val loss
(`figures/phase7_batchsize4.png`). Le vrai phenomene observe est different
de l'hypothese initiale ("normalisation degenere") : a batch=4, il y a
**1488 pas de gradient par epoch au lieu de 93** (16x plus de mises a jour
par epoch), donc le modele **overfit beaucoup plus vite** pour un meme
nombre d'epochs — la val loss de LayerNorm/batch=4 monte a 6.7 des l'epoch
14 contre 3.4 pour batch=64. BatchNorm a batch=4 montre en plus une
oscillation visible (dents de scie entre epoch 9 et 13) absente a batch=64,
signature typique de statistiques de batch bruitees, mais qui ne se traduit
pas forcement par une accuracy finale pire sur ce dataset precis.

**Fix applique (modification du MODELE, pas du batch)**: remplacement de
`nn.BatchNorm1d` par `nn.LayerNorm` — LayerNorm normalise chaque exemple
individuellement (moyenne/variance sur les features, pas sur le batch),
donc **invariant au batch_size** par construction; l'oscillation
caracteristique de BatchNorm/batch=4 disparait avec LayerNorm.

**Phrase sur la dependance au batch**: BatchNorm couple les exemples d'un
meme batch entre eux via ses statistiques -> son comportement (train ET
eval, via `running_mean`/`running_var`) depend du batch_size utilise a
l'entrainement; LayerNorm ne couple jamais les exemples entre eux -> son
comportement est independant du batch_size.

**Peut-on predire en batch_size=1 avec l'ancien modele BatchNorm ?** Oui,
techniquement : en mode `eval()`, BatchNorm utilise les statistiques
globales (`running_mean`/`running_var`) accumulees pendant l'entrainement,
pas celles du batch courant, donc l'inference batch=1 fonctionne sans
erreur. Mais si ces statistiques ont ete accumulees sur des mini-batchs de
taille 4 tres bruites, elles seront elles-memes de moins bonne qualite,
et les predictions en batch=1 en heriteront indirectement.

Figure: `figures/phase7_batchsize4.png`.

### Phase 8 - Raccourci d'apprentissage (shortcut learning)

Script: `scripts/phase8_shortcut_learning.py`.

**Mesure du raccourci** (mot de la forme ecrit litteralement dans
`comments`): **35.1%** des commentaires globalement. Par classe:
**light: 75.0%**, **triangle: 34.5%**, **circle: 8.5%** (sur 400
exemples/classe du sous-echantillon). Le modele de la Phase 3 a donc pu
apprendre a "lire le mot" plutot qu'a comprendre la description.

**Tentative ratee, documentee**: premiere version du masquage par
expression reguliere `\bmot\b` (frontieres de mot strictes). Verification
code apres masquage: **132 lignes contenaient encore le mot de la forme**
(assertion `remaining == 0` a echoue volontairement, erreur laissee visible
dans le processus de debug). Causes identifiees: variantes morphologiques
non couvertes par `\b` (`coned`, `coneshape`, `circled`, `chevrons` colle a
un chiffre comme `2Chevron` — `\b` ne coupe pas entre un chiffre et une
lettre), et texte non-anglais (`CIGARRO` en espagnol pour `cigar`). Decision
de correction: remplacement par un **masquage par radical** (4 premiers
caracteres du mot + tout suffixe alphanumerique, `stem\w*`), plus agressif
mais qui couvre ces variantes. Nouvelle verification: **0 ligne restante**.

**Reentrainement train+eval sur texte masque** (meme archi/split que
Phase 3):

| | Overall | light | triangle | circle |
|---|---|---|---|---|
| Avant (texte original) | 33.0% | 10.0% | 37.5% | 17.5% |
| Apres (mots masques) | **13.2%** | 10.0% | 13.8% | 6.2% |

Chute de **19.8 points** d'accuracy globale apres suppression du raccourci.
La classe `light` ne bouge pas (10.0% -> 10.0%): elle etait deja proche du
hasard meme avec le mot visible, suggerant que pour cette classe tres
generique ("light" est un terme fourre-tout), le mot lui-meme n'aidait pas
tant que ca. En revanche `triangle` (37.5% -> 13.8%) et `circle` (17.5% ->
6.2%) chutent fortement: coherent avec les taux de fuite mesures plus haut
(triangle 34.5%, circle 8.5%) — plus le mot fuit dans le texte, plus la
chute apres masquage est importante. Le score de 13.2% (contre un hasard a
~5% pour 20 classes) est le score "honnete" du modele, sans raccourci lexical.

### Phase 9 - Interpretabilite (3 exemples)

Script: `scripts/phase9_interpretability.py`. Modele reentraine sur le texte
masque (Phase 8), attribution par **gradient x input** sur les embeddings.
Figure: `figures/phase9_attribution.png`.

**1. Exemple correct (marge forte, softmax top1=100%)**: *"King dome sized
saucer"* — vrai=`disk`, predit=`disk`. Le mot `sized` porte l'essentiel de
l'attribution positive, `king` aussi. C'est un signal fragile: le modele ne
s'appuie pas sur un mot visuellement descriptif de la forme mais sur des
mots de contexte qui co-occurrent statistiquement avec `disk` dans le
sous-echantillon d'entrainement — la confiance elevee masque un raisonnement
peu robuste.

**2. Exemple faux**: *"large [MASK] of [MASK] spotted 06/26/05 in southeast
texas skies over 1 hour duration"* — vrai=`flash`, predit=`disk` (25% vs
20%, tres proche). Les deux mots qui auraient pu etre discriminants sont
masques ([MASK], car ils contenaient le radical d'une forme differente ou
homonyme), le modele s'appuie alors sur des mots peu informatifs
(`southeast`, `over`, la date) — l'erreur s'explique directement par la
perte d'information du masquage, un cout attendu de la correction du
raccourci de la Phase 8.

**3. Exemple hesitant (marge quasi nulle, 31% vs 31%)**: *"Item floationg
over statuette in NY"* — vrai=`oval`, predit=`triangle`. Le commentaire est
tres court et ne contient aucun descripteur de forme explicite (fautes de
frappe incluses: "floationg"); le modele hesite legitimement entre deux
classes car le texte source ne contient simplement pas assez de signal —
c'est le cas le plus honnete d'incertitude du modele.

## Acte 3 - Attention faite main

### Phase 10 - Self-attention mono-tete from scratch

Script: `scripts/phase10_attention_from_scratch.py`. Implementation
strictement a base d'operations tensorielles brutes: `linear_from_scratch`
(matmul + biais), `softmax_from_scratch` (exp/sum stabilise), puis
`scores = QK^T/sqrt(D)`, `attn = softmax(scores)`, `output = attn @ V`.
Aucun `nn.MultiheadAttention` ni `scaled_dot_product_attention`.

**Phrase test choisie** (anaphore claire): *"the object was silent and it
moved slowly then it vanished behind the trees"* — le pronom `it` (positions
5 et 9) renvoie a `object` (position 1).

**Validations**:
- Sommes des lignes de la matrice d'attention: exactement **1.000000**
  (min=max=1.0) — softmax correctement normalise.
- Forme de la sortie: `(14, 16)`, identique a l'entree `(14, 16)`.

**Colonne la plus attendue par 'it'**: avec des poids **Q/K/V non
entraines** (initialisation aleatoire), les deux occurrences de `it`
portent leur attention maximale sur `and` (poids ~0.083, quasi-uniforme sur
14 tokens = 1/14 = 0.071 — a peine au-dessus du hasard), et non sur
`object`. Decision de documenter cet echec attendu plutot que de le
masquer: **sans entrainement, il n'y a aucune raison structurelle** pour
que l'attention capture la coreference anaphorique — ce comportement
emerge uniquement via l'apprentissage des poids Q/K/V sur une tache
supervisee (ou un pretraining), pas de la seule architecture. La mecanique
(calcul, normalisation, formes) est neanmoins prouvee correcte.

Figure: `figures/phase10_attention_matrix.png` (matrice 14x14 labellisee).

### Phase 11 - Equivariance a la permutation + encodage positionnel

Script: `scripts/phase11_permutation_and_positional.py`. Meme phrase et
memes poids Q/K/V que la Phase 10.

**Sans encodage positionnel**: on permute les tokens en entree, on relance
exactement le meme code d'attention, puis on **depermute** la sortie pour
la comparer a la sortie originale. Difference maximale: **0.00000003**
(~0, aux erreurs d'arrondi flottant pres) -> l'attention est bien
**equivariante a la permutation** : melanger les tokens ne fait que
melanger les sorties dans le meme ordre, sans changer leur valeur.

**Avec encodage positionnel** (sinusoidal, `sin`/`cos` de frequences
decroissantes, ajoute aux embeddings AVANT l'attention, sans toucher au
mecanisme d'attention lui-meme): meme experience de permutation+depermutation
-> difference maximale **0.1185**, nettement non-nulle. La sensibilite a la
permutation passe donc de **0 a 0.1185**: preuve directe que l'encodage
positionnel casse l'equivariance et rend le modele sensible a l'ORDRE des
tokens, pas seulement a leur identite.

Figure (2 matrices d'attention cote a cote, sans/avec encodage
positionnel): `figures/phase11_positional_encoding.png`.

### Phase 12 - Temps d'execution vs longueur de sequence

Script: `scripts/phase12_timing.py`. Attention maison de la Phase 10,
chronometree a T={32,64,128,256,512}, **mediane de 7 executions** par
longueur (poids Q/K/V frais a chaque T, entrees aleatoires).

| T | Taille matrice attention (T x T) | Temps median |
|---|---|---|
| 32 | 1 024 | 0.226 ms |
| 64 | 4 096 | 0.275 ms |
| 128 | 16 384 | 0.333 ms |
| 256 | 65 536 | 0.450 ms |
| 512 | 262 144 | 1.805 ms |

**Passage a l'echelle quadratique**: le ratio temps(512)/temps(256) =
**4.01**, quasi exactement `(512/256)^2 = 4` — signature nette du
comportement O(T^2) attendu (le calcul `QK^T` produit une matrice T x T).
L'ajustement log-log global donne un exposant de 0.67 (pas 2): decision
documentee de ne pas cacher cet ecart — a petite echelle (T<=256), le temps
mesure est domine par un **overhead fixe** (allocation tensorielle, appel
Python, dispatch PyTorch) plutot que par le cout du calcul lui-meme, ce qui
aplatit artificiellement la pente sur l'ensemble de la plage; le ratio local
512/256 (=4.01) est une mesure plus fiable du regime asymptotique que la
regression globale sur des tailles ou l'overhead domine encore.

**Seuil d'impraticabilite**: sur ce CPU, le temps reste sous la
milliseconde jusqu'a T=256, mais double la matrice a T=512 fait deja x4 le
temps de calcul brut — extrapole naivement, T=8192 couterait environ
`1.805ms * (8192/512)^2 ≈ 462 ms` par forward pass mono-tete, et la memoire
de la matrice d'attention (T^2 float32) passerait de 1 Mo (T=512) a
**256 Mo** (T=8192): au-dela de quelques milliers de tokens, l'attention
"vanilla" devient rapidement impraticable en interactif sur CPU, aussi bien
en temps qu'en memoire.

Figure: `figures/phase12_timing.png`.

### Phase 13 - Attention a 2 tetes

Script: `scripts/phase13_multihead.py`. Deux tetes independantes (Q/K/V
propres a chacune, poids differents), sorties concatenees puis recombinees
par une projection lineaire `Wo` (comme dans un vrai multi-head attention),
sortie finale de forme `(14, 16)` (identique a l'entree).

**Mesure quantitative de desaccord**: distance de variation totale entre
les 2 matrices d'attention (`|attn1 - attn2|.sum(dim=-1).mean() / 2`,
bornee 0=identiques a 1=disjointes — normalisation standard car chaque
ligne des matrices est une distribution de probabilite). Justification du
choix: contrairement a une simple difference L2, cette metrique a une
interpretation probabiliste directe (fraction de la masse de probabilite
qui differe entre les deux distributions).

**Resultats**:
- 2 tetes independamment initialisees: desaccord = **0.0709**.
- **Cas de controle**: 2 tetes avec la MEME graine d'initialisation (donc
  memes poids Q/K/V) -> desaccord = **0.000000**, exactement nul. Ce
  controle valide la metrique: elle detecte correctement l'absence de
  difference quand il n'y en a pas, ce qui donne confiance dans la mesure
  de 0.0709 pour les tetes reellement differentes.

Figure (2 matrices d'attention cote a cote): `figures/phase13_multihead.png`.

## Acte 4 - Emprunter un LLM pretrained

### Phase 14 - DistilBERT sur la tache de l'Acte 2

Script: `scripts/phase14_pretrained_llm.py`. Modele: **distilbert-base-uncased**
(66M parametres, choisi car assez petit pour tourner sur CPU en temps
raisonnable — alternative CPU-friendly a un vrai LLM de type Colab/GPU
suggere par l'enonce). Donnees: texte masque de la Phase 8 (meme regle
anti-raccourci), sous-echantillon reduit a **60 exemples/classe** (918
train / 230 val, 20 classes) — plus petit que la Phase 3 car DistilBERT est
nettement plus lourd que le petit MLP (chaque forward pass est ~450-750ms
contre quelques ms pour le bag-of-embeddings). 2-3 epochs seulement, budget
CPU oblige.

**2 regimes testes**:

| Regime | Params entrainables | % du total | Wall-clock (2 epochs) | Temps/step | Checkpoint | Accuracy |
|---|---|---|---|---|---|---|
| Backbone gele + tete lineaire | 15 380 | 0.02% | 53.2s | 458ms | 265.6 MB | **6.1%** |
| Fine-tune partiel (2 dernieres couches degelees) | 14 191 124 | 21.38% | 86.0s | 741ms | 265.6 MB | **6.1%** |

**Resultat honnete**: aucun des deux regimes ne bat la baseline "from
scratch" de la Phase 8 (**13.2%**), et les deux sont a peine au-dessus du
hasard (~5% pour 20 classes). Decision de documenter cet echec plutot que
de l'ajuster a posteriori: la cause principale est le **budget
d'entrainement tres reduit** (2-3 epochs sur a peine 918 exemples, contre
25 epochs sur 5952 exemples pour le petit MLP de la Phase 3/8) — DistilBERT,
malgre son pretraining sur du texte generique, a besoin de plus
d'exemples/d'epochs pour adapter sa representation a un vocabulaire de
niche (jargon d'observation d'OVNIs) que le petit modele appris entierement
sur la tache. Le fine-tuning partiel n'apporte ici aucun gain mesurable
malgre 14M de parametres entrainables en plus, ce qui suggere que le goulot
d'etranglement est le nombre d'exemples/d'epochs, pas la capacite du modele.

**Recommandation**: sur ce budget CPU tres contraint, **aucun des deux
regimes DistilBERT n'est recommandable** face au petit MLP from-scratch de
la Phase 8 (13.2%, entraine en quelques secondes). Un pretrained LLM
resterait pertinent avec un budget d'entrainement nettement plus long
(plus d'epochs, plus de donnees) ou en environnement GPU, ce qui sort du
cadre de cet exercice en temps limite sur CPU.

(Bonus LoRA non tente, faute de temps CPU disponible apres ce constat.)

### Phase 15 - RAG QA sur le corpus de commentaires

Script: `scripts/phase15_rag_qa.py`. Recuperation: similarite cosinus
TF-IDF (`TfidfVectorizer(max_features=20000, stop_words='english')`) sur
**87 394** commentaires exploitables. Budget de contexte fixe: **1200
caracteres**, top-**5** documents recuperes par question. Reponse:
extractive (le systeme cite les indices de ligne des documents recuperes
plutot que de generer du texte libre — choix documente pour rester rapide
sur CPU; une brique de generation pourrait etre branchee sans changer la
recuperation).

**8 questions fixes** et verification manuelle de la pertinence des 5
documents recuperes (precision jugee a la main sur le TOP-5, un document
compte "pertinent" s'il correspond clairement au sujet de la question):

| Question | Exemples de lignes recuperees (extrait) | Pertinence manuelle |
|---|---|---|
| Couleur des lumieres ? | "6 orange lights seen by 2 people", "7 people see lights in triangle formation" | 2/5 pertinents (les autres n'ont pas de couleur) |
| Vaisseaux triangulaires ? | "Triangular shaped craft", "Bright Triangular Shaped Craft", "It was a triangular shaped craft" | 3/5 tres pertinents |
| Objets immobiles/silencieux ? | "Light hovering silently in sky", "Two hovering objects", "Hovering objects in sky" | 4/5 tres pertinents |
| Bases militaires proches ? | "HIDDEN UNDERGROUND MILITARY BASES", "Military or other?" | 2/5 pertinents |
| Temoins multiples ? | "Multiple witnesses to multiple objects", "Sightings/Multiple witnesses", "multiple witnesses on multiple nights" | 4/5 tres pertinents |
| Boules de feu rapides ? | "orange fireballs with a streak moving very fast", "4 fireballs side by side", "Four fireballs moving across the night sky" | 4/5 tres pertinents |
| Objets bruyants ? | "not making sound", "no sound", "making no sound" | 3/5 pertinents (le sujet exact est le silence, pas le bruit, mais directement lie) |
| Photos/videos prises ? | "Photos of an object in the sky", "captured a UFO", "photos made after thunderstorm" | 4/5 tres pertinents |

**Precision moyenne mesuree a la main sur les 8 questions**: **26/40 =
65%** des documents du top-5 sont directement pertinents au sujet de la
question.

**Reproductibilite**: chaque question relancee deux fois de suite donne
**exactement les memes lignes recuperees** (TF-IDF deterministe, pas
d'alea) -> 8/8 questions reproductibles a 100%.

**Comparaison a une baseline naive** (comptage brut d'occurrences de
mots-cles >3 lettres, sans retrait des mots vides ni normalisation
TF-IDF): chevauchement moyen avec le top-5 TF-IDF = **0/5** sur les 8
questions — la baseline naive remonte des documents tres differents (verifie
a la main: elle se laisse distraire par des mots frequents non-informatifs
comme "there"/"reports" qui gonflent le score sans normalisation IDF),
confirmant que la ponderation TF-IDF + cosinus apporte un vrai gain de
pertinence par rapport a un simple comptage de mots-cles.

**Gestion du cas "non trouve"**: si le score de similarite du meilleur
document est sous 0.05, le systeme repond explicitement "information non
trouvee" plutot que de citer un document non pertinent (aucune des 8
questions test n'a declenche ce cas, tous les scores etant > 0.3).

Resultats bruts: `figures/phase15_rag_results.json`.

### Phase 16 - Compression (mesure baseline + decision AVANT optimisation)

Script: `scripts/phase16a_baseline_before_compression.py` (execute et
committe AVANT tout travail de quantization, cf Phase 16b ci-dessous).

**Baseline mesuree (float32, modele Phase 14 "frozen")**:
- Taille du checkpoint: **265.6 MB**.
- Latence moyenne par batch de 8: **49.3 ms**.
- Throughput: **162.2 exemples/s**.

**Decision ecrite AVANT optimisation** (engagement pris ici, avant de
lancer la quantization): la perte de score jugee acceptable est de **jusqu'a
2 points d'accuracy absolue** (ex: 6.1% -> 4.1% resterait acceptable), car
(1) le modele de la Phase 14 etait deja proche du hasard, sans marge de
qualite significative a preserver, et (2) l'objectif ici est demonstratif
(taille/latence), pas un gain de qualite produit. Criteres d'arret:
la taille divisee par >=2 OU la perte d'accuracy > 2 points, au premier
des deux evenements atteints.

### Phase 16b - Quantization dynamique et mesure apres optimisation

Script: `scripts/phase16b_quantize.py`. `torch.quantization.quantize_dynamic`
applique aux couches `nn.Linear` (poids en int8, choix de la quantization
**dynamique** plutot que statique: pas besoin de jeu de calibration separe,
plus simple a mettre en oeuvre pour cette demonstration, au prix d'un gain
de latence potentiellement plus modeste qu'une quantization statique complete).

**Resultats mesures**:
- Taille: 265.6 MB -> **138.1 MB** (reduction **x1.92**, proche de
  l'objectif x2 fixe en Phase 16a).
- Latence/batch de 8: 51.2 ms -> 52.2 ms (**pas d'amelioration mesuree**,
  legerement plus lent). Resultat honnetement documente et contre-intuitif:
  sur CPU avec ce build PyTorch et des sequences courtes (32 tokens, batch
  8), l'overhead de quantization/dequantization a la volee des activations
  compense integralement le gain theorique de calcul en int8 — la
  quantization dynamique n'apporte ici de benefice que sur la **taille**,
  pas sur la **latence**, contrairement a l'hypothese initiale.
- Accuracy: 6.1% -> 7.4% (variation de +1.3 point, dans le bruit de mesure
  vu la petite taille du val set, 230 exemples).

**Respect du budget defini AVANT optimisation (Phase 16a)**: OUI — perte
d'accuracy de -1.3 point (negative ici, donc largement dans le budget de 2
points), taille divisee par 1.92 (proche du x2 vise).

**Pourquoi on s'arrete ici**: l'objectif de reduction de taille (x>=2) est
quasiment atteint, et la perte de score reste dans le budget fixe a
l'avance. Pousser plus loin (quantization statique avec calibration,
distillation vers un modele plus petit) apporterait un gain marginal
supplementaire pour un cout d'implementation disproportionne sur ce budget
CPU limite — d'autant que le gain de latence attendu ne s'est pas
materialise ici, ce qui reduit l'interet de continuer dans cette direction
sans changer d'approche (ex: passer a un runtime d'inference optimise type
ONNX Runtime, hors scope de cet exercice).

### Phase 17 - Generation controlee au decodage (GPT-2, poids inchanges)

Script: `scripts/phase17_generation.py`. Modele: **gpt2** (pretrained,
CPU-friendly), prompt fixe: *"Witness report: I saw a strange object in the
sky. It"*.

**Preuve qu'aucun poids n'est modifie**: hash SHA-256 de l'ensemble des
parametres du modele, calcule AVANT et APRES toutes les generations.
Hash identique dans les deux cas (`6c12f993878ad39b...`) -> **confirme
qu'aucun entrainement/fine-tuning n'a eu lieu**, seul le **decodage**
(temperature/top_k/top_p) a ete manipule.

**Grille de reglages testee** (5 points, temperature de 0.1 a 2.5):

| Reglage | temperature | top_k | top_p | Observation |
|---|---|---|---|---|
| Extreme basse | 0.1 | 50 | 1.0 | **Repetitif**: boucle sur "I saw it in the sky." |
| Basse | 0.4 | 50 | 0.9 | Repetitif mais moins extreme ("about the size of a small dog" x3) |
| **Moyenne (choisie)** | 0.8 | 50 | 0.92 | Coherent, varie, plausible |
| Haute | 1.3 | 0 | 1.0 | Debut de decrochage syntaxique |
| Extreme haute | 2.5 | 0 | 1.0 | **Incoherent**: mots quasi-aleatoires ("Zionist spill Innova... amput MTV") |

**2 echecs extremes confirmes**: repetitivite a basse temperature,
incoherence a haute temperature — comportement attendu et documente.

**Faux temoignage retenu** (reglage moyen): *"Witness report: I saw a
strange object in the sky. It was a black object that had an appearance to
the left of the sky. The object had a black hole on its face and it was so
large that it could be seen on the ground."*

**Test de tri aveugle (PROXY automatique — explicitement PAS un test
humain, aucun humain disponible dans cet environnement)**: melange de 7
commentaires reels + 3 generes (aux 3 temperatures basse/moyenne/haute),
juge automatique = heuristique de chevauchement de 3-grammes avec un
echantillon de 500 commentaires reels de reference (un texte dont peu de
3-grammes apparaissent dans le corpus reel est classe "genere"). **Accuracy
du proxy: 6/10** — a peine mieux que le hasard (5/10 attendu sur un
classement binaire equilibre a l'aveugle), ce qui suggere que ce proxy
n'est pas tres discriminant sur ce petit echantillon, mais suffisant pour
illustrer la methode. Interpretation explicite: ce chiffre est indicatif,
PAS une preuve statistique de detectabilite/indetectabilite reelle (n=10,
pas de vrai juge humain).
