import pandas as pd

# 1) Veri setini oku
df = pd.read_csv('....\df_model.csv') #verilerin bulunduğu dosya yolunu verin.
print("[INFO] Veri yüklendi, shape:", df.shape)

# 2) Hedef sütunu belirt
target_col = 'mcc_top12'

# 3) %2'lik örneklem büyüklüğünü hesapla
n_total = int(len(df) * 0.02)

# 4) Kaç sınıf var?
n_classes = df[target_col].nunique()

# 5) Her sınıftan alınacak örnek sayısı
n_per_class = n_total // n_classes

# 6) Her sınıftan eşit sayıda örnek al
df_sample = df.groupby(target_col).sample(n=n_per_class, random_state=42)

print("[INFO] Örnek set shape:", df_sample.shape)
print(df_sample[target_col].value_counts())

# 7) Yeni veri setini CSV olarak kaydet
df_sample.to_csv('....\df_sample.csv',
                 index=False, encoding='utf-8')

print("[INFO] Örnek set CSV dosyasına kaydedildi.")


