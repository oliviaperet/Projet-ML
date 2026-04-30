# ============================================
# MODÉLISATION ML
# Détection de faux profils Instagram
# ============================================


# ============================================
# 1. IMPORTATION DES LIBRAIRIES
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import pickle


# ============================================
# 2. CHARGEMENT DES DONNÉES PROPRES
# ============================================

df = pd.read_csv("../data/instagram_clean.csv")
print("Shape:", df.shape)
print(df.head())


# ============================================
# 3. SÉPARATION FEATURES / CIBLE
# ============================================

X = df.drop(columns=['label'])
y = df['label']

print("X shape:", X.shape)
print("y shape:", y.shape)


# ============================================
# 4. SPLIT TRAIN / TEST
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)


# ============================================
# 5. NORMALISATION
# ============================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ============================================
# 6. MODÈLE 1 : KNN
# ============================================

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
acc_knn = accuracy_score(y_test, y_pred_knn)
print("KNN Accuracy:", acc_knn)
print(classification_report(y_test, y_pred_knn))


# ============================================
# 7. MODÈLE 2 : DECISION TREE
# ============================================

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)
print("Decision Tree Accuracy:", acc_dt)
print(classification_report(y_test, y_pred_dt))


# ============================================
# 8. MODÈLE 3 : SVM
# ============================================

svm = SVC(kernel='rbf', random_state=42)
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)
acc_svm = accuracy_score(y_test, y_pred_svm)
print("SVM Accuracy:", acc_svm)
print(classification_report(y_test, y_pred_svm))


# ============================================
# 9. COMPARAISON DES MODÈLES
# ============================================

resultats = pd.DataFrame({
    'Modèle': ['KNN', 'Decision Tree', 'SVM'],
    'Accuracy': [acc_knn, acc_dt, acc_svm]
})

print(resultats)

resultats.plot(kind='bar', x='Modèle', y='Accuracy')
plt.title("Comparaison des modèles")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.show()


# ============================================
# 10. SAUVEGARDE DU MEILLEUR MODÈLE
# ============================================

meilleur_acc = max(acc_knn, acc_dt, acc_svm)
if meilleur_acc == acc_knn:
    meilleur_modele = knn
    print("Meilleur modèle : KNN")
elif meilleur_acc == acc_dt:
    meilleur_modele = dt
    print("Meilleur modèle : Decision Tree")
else:
    meilleur_modele = svm
    print("Meilleur modèle : SVM")

with open("../models/model.pkl", "wb") as f:
    pickle.dump(meilleur_modele, f)

with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Modèle sauvegardé !")
