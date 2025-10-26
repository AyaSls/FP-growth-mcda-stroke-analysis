# Analyse des Règles d'Association avec Pondération Multi-Critères (MCDA)

## 🚀 Description du Projet
Ce projet applique l'algorithme **FP-Growth** pour extraire des **règles d'association** à partir d'un dataset santé.  
Plusieurs métriques (PS, Zhang, IG, Kappa, Laplace, Conviction, Leverage…) sont calculées pour évaluer les règles.  
Une approche **MCDA (Multi-Criteria Decision Analysis)** est utilisée pour agréger ces métriques et obtenir un **score global**.  
Les résultats sont visualisés via **graphes 2D, 3D, radar et heatmaps**, permettant d’identifier les patterns significatifs et les règles les plus pertinentes.

---

## 👩‍💻 Auteur
- **Aya Slassi**  
- **Bouthaina Tricha**  

---

## 📚 Contexte
Projet réalisé dans le cadre du module **Data Mining** du Master en **Sciences et Technologies – Data Science & Systèmes Intelligents (FST)**.  
Objectif : découvrir et analyser les relations entre facteurs de risque et probabilité d’AVC à partir du **Stroke Prediction Dataset**.

---

## ⚙️ Fonctionnalités
- Extraction d’**itemsets fréquents** avec FP-Growth  
- Génération et filtrage des **règles d’association**  
- Calcul de métriques personnalisées :  
  - PS, Zhang, Centered Confidence, Conviction, Information Gain, Kappa, Laplace, Leverage  
- Pondération multicritère (MCDA) pour classer les règles  
- Visualisations :
  - Scatter plot 2D avec score MCDA  
  - Heatmap de corrélation  
  - Graphiques **parallel coordinates** pour top règles  
  - Radar charts pour top règles  
  - Histogrammes des métriques  
  - Nuage de points 3D

---

## 📦 Prérequis
- Python 3.8 ou supérieur  
- Bibliothèques Python :
```bash
pip install pandas numpy matplotlib seaborn mlxtend
