# Prévision de prix boursiers avec un modèle Transformer

Projet exploratoire de prévision de séries temporelles financières : un modèle Transformer (TensorFlow/Keras) est entraîné sur l'historique des prix de clôture d'un titre, puis utilisé pour générer des prévisions à court terme. Une petite application web Flask permet de tester le modèle.

> Projet pédagogique. Les prédictions ne constituent pas un conseil en investissement.

## Principe

1. **Données** : prix de clôture (colonne `Close`) d'un fichier CSV. Les données ne sont pas incluses dans le dépôt.
2. **Préparation** : normalisation MinMax entre 0 et 1, puis découpage en séquences de 30 jours pour prédire le jour suivant.
3. **Modèle** : encodage positionnel, puis 6 blocs Transformer, chacun composé de :
   - une attention multi-têtes (4 têtes, dimension 128),
   - un réseau feed-forward (dimension 256),
   - une normalisation de couche et un dropout de 0,2.
4. **Entraînement** : optimiseur Adam (learning rate 0,0005, gradient clipping à 1,0), perte MSE, batch de 32, jusqu'à 50 époques, 20 % des données pour la validation, arrêt anticipé (patience de 20 époques).
5. **Prévision** : génération récursive. Chaque valeur prédite est réinjectée dans la séquence d'entrée pour prédire la suivante, donc l'erreur s'accumule avec l'horizon.

## Structure du dépôt

```
.
├── app.py                # application Flask (route /predict)
├── model.py              # couches PositionalEncoding et TransformerBlock
├── entrainement.py       # entraînement, évaluation et graphiques
├── transformer_model.h5  # modèle entraîné
├── templates/
│   └── index.html        # page de l'application
├── images/               # figures utilisées dans ce README
├── data/                 # données (non versionnées)
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/ndiayeamadou-git/<nom-du-depot>.git
cd <nom-du-depot>
python -m venv .venv
source .venv/bin/activate        # sous Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

1. Placez votre fichier de prix (CSV avec une colonne `Close`) dans `data/`.
2. Dans `app.py` et `entrainement.py`, remplacez le chemin du fichier de données par le vôtre (par exemple `data/prix.csv`).
3. Entraînez le modèle (écrase `transformer_model.h5`) :

```bash
python entrainement.py
```

4. Lancez l'application, puis ouvrez http://127.0.0.1:5000 :

```bash
python app.py
```

## Résultats

Mesures obtenues lors de l'entraînement, sur les prix normalisés entre 0 et 1 :

| Mesure | Valeur |
|---|---|
| Erreur absolue moyenne (MAE) | 0,1535 |
| Perte de validation (MSE) | 0,0392 |

![Évolution de la perte](images/courbe_perte.png)

Les pertes d'entraînement et de validation se stabilisent après une dizaine d'époques, avec un écart modéré entre les deux courbes. Le modèle ne sur-apprend donc pas fortement, mais la perte reste élevée : une erreur absolue de 0,1535 sur une échelle normalisée représente environ 15 % de l'amplitude des prix.

Série des prix utilisée (prix bruts, avant normalisation) :

![Prix réels](images/prix_reels.png)

## Limites et pistes d'amélioration

- **Performance** : le modèle n'a pas été comparé à une référence simple (par exemple prédire le prix de la veille), ce qui est nécessaire pour juger son apport réel.
- **Rupture dans la série** : les prix bruts présentent une baisse brutale vers le jour 155, qui n'a pas été corrigée (par exemple par des prix ajustés ou un travail sur les rendements).
- **Prédiction récursive** : l'erreur s'accumule avec l'horizon de prévision.
- **Variables** : le modèle n'utilise que le prix de clôture. Pistes : volumes, indicateurs techniques, comparaison avec un LSTM, optimisation des hyperparamètres avec Optuna, évaluation sur une période de test séparée dans le temps.
