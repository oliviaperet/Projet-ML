import pandas as pd
import json

with open("data/fakeAccountData.json", "r") as f:
    df_fake = pd.DataFrame(json.load(f))

with open("data/realAccountData.json", "r") as f:
    df_real = pd.DataFrame(json.load(f))

df_train = pd.read_csv("data/train.csv")
df_test = pd.read_csv("data/test.csv")

df_json = pd.concat([df_fake, df_real], ignore_index=True)
df_csv = pd.concat([df_train, df_test], ignore_index=True)

df_final = pd.concat([df_json, df_csv], ignore_index=True)

print(df_final.shape)
print(df_final.head())

df_final.to_csv("data/instagram_raw.csv", index=False)
print("Fichier sauvegardé !")