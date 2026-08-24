# Prédiction de la Vitesse du Vent — ELM vs MLP

**Comparaison d'une Extreme Learning Machine et d'un Multi-Layer Perceptron pour la prévision horaire du vent**
*Mini Projet · Réseaux de Neurones Artificiels · Master BIAM 2025–2026*

> 🇬🇧 [Readme in English](README.md)

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.3-orange)

---

Prédire la vitesse du vent horaire à l'instant **t+11** à partir des 10 observations précédentes (fenêtre glissante), en comparant deux approches neuronales de philosophies opposées :

- **ELM** (Extreme Learning Machine) — poids d'entrée aléatoires, poids de sortie en forme fermée par pseudo-inverse de Moore–Penrose. Entraînement en millisecondes.
- **MLP** (Multi-Layer Perceptron, 10→50→25→1, ReLU + Adam) — rétropropagation itérative avec arrêt précoce.

## Résultats

![Comparaison des prédictions ELM vs MLP](figures/predictions_comparison.png)

**Jeu de test (198 échantillons) :**

| Métrique | ELM | MLP |
|---|---|---|
| RMSE | 4,812 | **4,062** |
| MAE | 1,960 | **1,134** |
| R² | 0,288 | **0,493** |
| MAPE | 35,17 % | **14,08 %** |
| Temps d'entraînement | **0,042 s** | 0,231 s |

## Enseignements clés

- **Le MLP gagne sur toutes les métriques de qualité** : RMSE inférieur de 15,6 %, R² supérieur de 70,7 %, résidus quasi-gaussiens contre une queue asymétrique pour l'ELM.
- **L'ELM est 5,5× plus rapide** (0,04 s !) mais prédit des vitesses de vent *négatives* physiquement impossibles (jusqu'à −2,3 m/s) et généralise mal (ratio RMSE test/train de 1,75).
- La seule faiblesse du MLP est la **sous-estimation des rafales extrêmes** — le mode de défaillance le moins critique pour un usage opérationnel.
- Verdict : pour cette tâche, les 0,19 s d'entraînement supplémentaires du MLP achètent une fiabilité que l'ELM ne peut pas égaler.

## Structure du dépôt

```
├── mini_projet.ipynb      # Étude complète exécutée : données → les 2 modèles → évaluation
├── ELM_Regressor.py       # Implémentation ELM autonome (NumPy, pseudo-inverse)
├── MLP_Regressor.py       # MLP autonome (scikit-learn MLPRegressor)
├── data/windSpeedData.txt # Série horaire de vitesse du vent (1000 points)
└── figures/               # Figure de résultats
```

## Exécution

```bash
pip install -r requirements.txt
jupyter notebook mini_projet.ipynb     # ou : python MLP_Regressor.py / python ELM_Regressor.py
```

## Auteur

**Jaouad El Morabit** — Master BIAM 2025–2026
Voir aussi : [video-object-tracking-portfolio](https://github.com/jawadelMorabit-smi/video-object-tracking-portfolio) · [eye-cataract-detection](https://github.com/jawadelMorabit-smi/eye-cataract-detection) · [radiogenomics-analytics-framework](https://github.com/jawadelMorabit-smi/radiogenomics-analytics-framework)
