#Bu python dosyasının amacı: Farklı veri kaynaklarından (kart, kullanıcı, işlem, MCC ve fraud etiketleri) gelen verileri birleştirip
# temiz bir tablo oluşturarak analiz veya modelleme için hazır hale getirmektir.

#GEREKLİ KÜTÜPHANELER
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

data_dir = "..../data/" #verilerin bulunduğu dosya yolunu verin.
# CSV dosyaları
cards = pd.read_csv(f'{data_dir}cards_data.csv')
users = pd.read_csv(f'{data_dir}users_data.csv')

# MCC JSON
with open(f'{data_dir}mcc_codes.json', 'r') as f:
    mcc_data = json.load(f)
mcc = pd.DataFrame(list(mcc_data.items()), columns=['code', 'mcc_description'])
mcc["code"] = mcc["code"].astype(int)

# Fraud JSON
with open(f'{data_dir}train_fraud_labels.json', 'r') as f:
    fraud_data = json.load(f)
fraud_data = fraud_data["target"]
fraud = pd.DataFrame(list(fraud_data.items()), columns=['transaction_id', 'fraud_label'])
fraud["transaction_id"] = fraud["transaction_id"].astype(int)
chunksize = 200000
df_list = []

for chunk in pd.read_csv(f'{data_dir}transactions_data.csv', chunksize=chunksize):
    temp = chunk.merge(cards, left_on='card_id', right_on='id', suffixes=('', '_card'))
    temp = temp.merge(users, left_on='client_id', right_on='id', suffixes=('', '_user'))
    temp = temp.merge(mcc, left_on='mcc', right_on='code', how='left')
    temp = temp.merge(fraud, left_on='id', right_on='transaction_id', how='left')

    temp.drop(columns=['id_card','id_user','transaction_id','client_id_card','code'], inplace=True, errors='ignore')
    df_list.append(temp)

df_clean = pd.concat(df_list, ignore_index=True)
print("Son tablo şekli:", df_clean.shape)
print(df_clean.head())
df_clean.to_csv(f'{data_dir}df.csv', index=False)
