# Mini projet NLP – Classification de rapports médicaux

## Objectif
Ce projet montre un pipeline NLP simple pour classer des rapports médicaux en plusieurs catégories.  
Il utilise Python et scikit-learn avec un dataset d’exemple en français.

## Contenu du projet

projet_data_science_nlp/
│
├─ data/
│   └─ medical_reports.csv   # Dataset d'exemple
│
├─ model/
│   ├─ model.pkl            # Modèle entraîné
│   └─ vectorizer.pkl       # TF-IDF sauvegardé
│
├─ notebook/
│   └─ NLP_project.ipynb    # Notebook complet
│
└─ README.md

## Étapes réalisées dans le notebook

1. Chargement du dataset CSV  
2. Nettoyage du texte (minuscules, suppression de ponctuation)  
3. Préparation des labels pour multilabel  
4. Transformation du texte en vecteurs TF-IDF  
5. Séparation en jeux d’entraînement et de test  
6. Entraînement d’un modèle Logistic Regression multilabel  
7. Test d’une prédiction sur un texte médical

## Comment tester le modèle

Dans le notebook, tu peux prédire la catégorie d’un nouveau texte avec ce code :

```python
import joblib

# Charger le modèle et le vectorizer
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Exemple de texte à prédire
test = ["patient avec toux et fièvre depuis 3 jours"]
X_new = vectorizer.transform(test)
pred = model.predict(X_new)

# Afficher la prédiction
from sklearn.preprocessing import MultiLabelBinarizer
mlb = MultiLabelBinarizer()
mlb.fit([['diabete'], ['infection_respiratoire'], ['migraine'], ['pathologie_cardiaque']])
print("Prediction:", mlb.inverse_transform(pred))