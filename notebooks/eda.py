# ============================================
# ANALYSE EXPLORATOIRE DES DONNÉES (EDA)
# Détection de faux profils Instagram
# ============================================


# ============================================
# 1. IMPORTATION DES LIBRAIRIES
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer


# ============================================
# 2. CHARGEMENT DES DONNÉES BRUTES
# ============================================

df = pd.read_csv("../data/instagram_raw.csv")
print("Shape:", df.shape)
print(df.head())


# ============================================
# 3. EXPLORATION DES DONNÉES MANQUANTES
# ============================================

print(df.info())
print(df.isnull().sum())


# ============================================
# 4. FUSION DES COLONNES DOUBLONS
# ============================================

df['label'] = df['isFake'].combine_first(df['fake'])
df['is_private'] = df['userIsPrivate'].combine_first(df['private'])
df['has_profile_pic'] = df['userHasProfilPic'].combine_first(df['profile pic'])

df = df.drop(columns=['isFake', 'fake', 'userIsPrivate', 'private',
                       'userHasProfilPic', 'profile pic'])

print("Après fusion doublons:", df.shape)
print(df.isnull().sum())


# ============================================
# 5. FUSION DES COLONNES SIMILAIRES
# ============================================

df['followers'] = df['userFollowerCount'].combine_first(df['#followers'])
df['following'] = df['userFollowingCount'].combine_first(df['#follows'])
df['posts'] = df['userMediaCount'].combine_first(df['#posts'])
df['bio_length'] = df['userBiographyLength'].combine_first(df['description length'])
df['username_digit_ratio'] = df['usernameDigitCount'].combine_first(df['nums/length username'])
df['username_length'] = df['usernameLength'].combine_first(df['fullname words'])

df = df.drop(columns=['userFollowerCount', '#followers', 'userFollowingCount',
                       '#follows', 'userMediaCount', '#posts', 'userBiographyLength',
                       'description length', 'usernameDigitCount', 'nums/length username',
                       'usernameLength', 'fullname words'])

print("Après fusion similaires:", df.shape)
print(df.isnull().sum())


# ============================================
# 6. IMPUTATION DES NaN RESTANTS
# ============================================

imputer = SimpleImputer(strategy='most_frequent')
cols_to_impute = ['nums/length fullname', 'name==username', 'external URL']
df[cols_to_impute] = imputer.fit_transform(df[cols_to_impute])

print("NaN restants:")
print(df.isnull().sum())


# ============================================
# 7. VISUALISATION : DISTRIBUTION FAUX/VRAIS
# ============================================

df['label'].value_counts().plot(kind='bar')
plt.title("Distribution faux vs vrais profils")
plt.xticks([0, 1], ['Vrai', 'Faux'], rotation=0)
plt.xlabel("Type de profil")
plt.ylabel("Nombre")
plt.show()


# ============================================
# 8. VISUALISATION : BOXPLOT FOLLOWERS
# ============================================

df.boxplot(column='followers', by='label')
plt.title("Followers : Vrai vs Faux profil")
plt.show()


# ============================================
# 9. VISUALISATION : HISTOGRAMME FOLLOWERS
# ============================================

df['followers'].hist()
plt.title("Distribution du nombre de followers")
plt.xlabel("Followers")
plt.ylabel("Fréquence")
plt.show()


# ============================================
# 10. SAUVEGARDE DU DATASET PROPRE
# ============================================

df.to_csv("../data/instagram_clean.csv", index=False)
print("Dataset propre sauvegardé !")
print(df.shape)