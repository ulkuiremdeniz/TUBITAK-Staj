#GEREKLİ KÜTÜPHANELER
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import joblib

# Veri Yükleme
df = pd.read_csv('....\df_sample.csv') #verilerin bulunduğu dosya yolunu verin. (veri seti çok büyük olduğu için hypertuning işlemi verilerin %2 lik kısımı ile gerçekleştirilmiştir.)
print("[INFO] Veri yüklendi, shape:", df.shape)


# Datetime işlemleri
df['acct_open_date'] = pd.to_datetime(df['acct_open_date'], errors='coerce')
df['current_date'] = pd.to_datetime(df['current_date'], errors='coerce')
df['account_age_months'] = (df['current_date'].dt.year - df['acct_open_date'].dt.year) * 12 + \
                           (df['current_date'].dt.month - df['acct_open_date'].dt.month)
print("[INFO] Datetime işlemleri tamamlandı.")


# Gereksiz kolonları düşür
drop_cols = ['date','id', 'client_id','card_id','merchant_id','year_pin_last_changed',
             'expires','address','acct_open_date','current_date','zip','merchant_state','merchant_city']
df.drop(columns=drop_cols, inplace=True, errors='ignore')
print("[INFO] Gereksiz kolonlar düşürüldü, shape:", df.shape)


# 'Others' kategorisini çıkar
df = df[df['mcc_top12'] != 'Others'].copy()
print("[INFO] 'Others' kategorisi çıkarıldı, shape:", df.shape)


# Düşük kardinaliteli kategorik kolonlar -> OneHotEncoding
low_card_cols = ['use_chip', 'card_brand', 'card_type',
                 'has_chip', 'card_on_dark_web', 'gender', 'part_of_day']

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_array = ohe.fit_transform(df[low_card_cols])
ohe_cols = ohe.get_feature_names_out(low_card_cols)
df[ohe_cols] = ohe_array
df.drop(columns=low_card_cols, inplace=True)
print("[INFO] OneHotEncoding tamamlandı, shape:", df.shape)


#  Target encoding / label encode target
target_col = 'mcc_top12'
le = LabelEncoder()
df[target_col] = le.fit_transform(df[target_col])
print("[INFO] Target encode tamamlandı.")


#  Train/test split
X = df.drop(columns=[target_col])
y = df[target_col]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("**************************************************")
print(X_train.shape)
print(X_test.shape)


# Test verisini kaydet
X_test_out = X_test.copy()
X_test_out[target_col] = y_test.values  # hedef sütun eklendi

save_path = "........\\test_encoded.csv" #dosya yolunu verin.
X_test_out.to_csv(save_path, index=False, encoding='utf-8-sig')

print(f"[INFO] Test seti kaydedildi: {save_path}")


#-----------------------------------------------------------------------------

# Pipeline oluştur
pipeline = Pipeline([
    ('scaler', MinMaxScaler()),
    ('feature_selection', 'passthrough'),
    ('dim_red', 'passthrough'),
    ('classifier', RandomForestClassifier())
])

# Parametre gridini hazırla
param_grid = [
    {
        # RandomForest
         'scaler': [MinMaxScaler()],
        'classifier': [RandomForestClassifier(random_state=42,class_weight='balanced')],

        'feature_selection': [
            'passthrough',
            VarianceThreshold(threshold=0.01),
            SelectKBest(score_func=f_classif, k=10),
            SelectKBest(score_func=f_classif, k=20),
        ],
        'dim_red': [
            'passthrough',
            PCA(n_components=10),
            PCA(n_components=20),
        ]
    },
    {
        # XGBoost
        'scaler': [MinMaxScaler()],
        'classifier': [XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)],
        'feature_selection': [
            'passthrough',
            SelectKBest(score_func=f_classif, k=10),
            SelectKBest(score_func=f_classif, k=20),
        ],
        'dim_red': [
            'passthrough',
            PCA(n_components=10),
            PCA(n_components=20),
        ]
    },
    {
        # CatBoost
        'scaler': [MinMaxScaler()],
        'classifier': [CatBoostClassifier(verbose=0, random_state=42)],
        'feature_selection': [
            'passthrough',
            SelectKBest(score_func=f_classif, k=10),
            SelectKBest(score_func=f_classif, k=20),
        ],
        'dim_red': [
            'passthrough',
            PCA(n_components=10),
            PCA(n_components=20),
        ]
    }

]
# GridSearchCV çalıştır
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring='f1_macro',
    n_jobs=1,
    verbose=2
)

grid_search.fit(X_train, y_train)

# Sonuçlar
print("En iyi skor:", grid_search.best_score_)
print("En iyi parametreler:", grid_search.best_params_)


# Test setinde en iyi modeli değerlendir
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred))


best_model = grid_search.best_estimator_
model_path = ".....\\best_pipeline.pkl" # modelin kaydedileceği dosya yolunu verin.
joblib.dump(best_model, model_path)

print(f"[INFO] En iyi pipeline kaydedildi: {model_path}")


# Pipeline adımlarını çek
scaler = best_model.named_steps['scaler']
feature_selection = best_model.named_steps['feature_selection']
dim_red = best_model.named_steps['dim_red']
classifier = best_model.named_steps['classifier']

# Train ve Test tahminleri
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# Performans metrikleri
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
f1_macro = f1_score(y_test, y_test_pred, average='macro')
f1_weighted = f1_score(y_test, y_test_pred, average='weighted')

# Sonuçları ekrana yazdır
print("----------- En İyi Model Parametreleri ve Performans -----------")
print(f"Scaler: {scaler}")
print(f"Feature Selection: {feature_selection}")
print(f"Dimensionality Reduction: {dim_red}")
print(f"Model: {classifier}")
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"F1 Macro: {f1_macro:.4f}")
print(f"F1 Weighted: {f1_weighted:.4f}")


# Label mapping
label_mapping = dict(zip(le.transform(le.classes_), le.classes_))

print("[INFO] Label Mapping (encode -> original):")
for k, v in label_mapping.items():
    print(f"{k} -> {v}")


