import pandas as pd

# CSV dosyanı oku
df = pd.read_csv("....\\test_encoded.csv") #test verilerin bulunduğu dosya yolunu verin.

# Eğer id kolonu yoksa ekle
if "id" not in df.columns:
    df.insert(0, "id", range(1, len(df) + 1))  # 1’den başlayarak her satıra benzersiz id

# Güncellenmiş CSV'yi kaydet
df.to_csv("test_encoded_with_id.csv", index=False)

print("'id' kolonu eklendi ve 'test_encoded_with_id.csv' olarak kaydedildi.")
