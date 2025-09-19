import streamlit as st
import requests
import json
import pandas as pd

st.set_page_config(page_title="Finansal İşlem Kategori Tahmin Arayüzü", page_icon="💳")

st.title("💳 Finansal İşlem Kategori Tahmini")
st.write("Bu arayüz ile FastAPI modelinize JSON formatında finansal işlem verisi yükleyip işlem kategorilerini tahmin edebilirsiniz.")

# FastAPI endpoint
API_URL = "http://localhost:8000/predict"

# Test verilerinin bulunduğu CSV dosyası
TEST_DATA_PATH = "test_encoded_with_id.csv"  # CSV dosyan bu klasörde olmalı
test_df = pd.read_csv(TEST_DATA_PATH)

# Modelin beklediği feature sırası
feature_order = [
    "amount", "card_number", "cvv", "num_cards_issued", "credit_limit",
    "current_age", "retirement_age", "birth_year", "birth_month", "latitude",
    "longitude", "per_capita_income", "yearly_income", "total_debt", "credit_score",
    "num_credit_cards", "year", "month", "day", "hour", "day_of_week", "is_weekend",
    "pin_age_months", "months_to_expiry", "old_pin_flag", "near_expiry_flag",
    "account_age_months", "use_chip_Chip Transaction", "use_chip_Online Transaction",
    "use_chip_Swipe Transaction", "card_brand_Amex", "card_brand_Discover",
    "card_brand_Mastercard", "card_brand_Visa", "card_type_Credit",
    "card_type_Debit", "card_type_Debit (Prepaid)", "has_chip_NO", "has_chip_YES",
    "card_on_dark_web_No", "gender_Female", "gender_Male",
    "part_of_day_akşam", "part_of_day_gece", "part_of_day_sabah",
    "part_of_day_öğleden sonra"
]

st.subheader("JSON Dosyası Yükle")

uploaded_file = st.file_uploader("Bir JSON dosyası yükleyin", type=["json"])

if uploaded_file is not None:
    try:
        data = json.load(uploaded_file)
        st.json(data)

        # Feature kontrolü
        if "features" not in data:
            st.error("⚠️ JSON formatı yanlış! 'features' anahtarı bulunamadı.")
        else:
            missing = [f for f in feature_order if f not in data["features"]]
            extra = [f for f in data["features"] if f not in feature_order]

            if missing:
                st.error(f"⚠️ Eksik feature(lar): {missing}")
            elif extra:
                st.warning(f"ℹ️ Beklenmeyen feature(lar): {extra} (model bunları görmezden gelecektir)")
            else:
                st.success("✅ Feature kontrolü geçti.")

                if st.button("Tahmin Al"):
                    response = requests.post(API_URL, json=data)
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"📌 Tahmin Edilen Sınıf: {result['predicted_class']}")

                        # Gerçek sınıfı bulmak için ID kullan
                        if "id" in data:
                            gerçek_satır = test_df[test_df["id"] == data["id"]]
                            if not gerçek_satır.empty:
                                # Encode -> Label mapping
                                label_mapping = {
                                    0: "Automotive Service Shops",
                                    1: "Department Stores",
                                    2: "Drug Stores and Pharmacies",
                                    3: "Eating Places and Restaurants",
                                    4: "Fast Food Restaurants",
                                    5: "Grocery Stores, Supermarkets",
                                    6: "Miscellaneous Food Stores",
                                    7: "Money Transfer",
                                    8: "Service Stations",
                                    9: "Taxicabs and Limousines",
                                    10: "Tolls and Bridge Fees",
                                    11: "Wholesale Clubs"
                                }

                                gerçek_sınıf_encoded = gerçek_satır["mcc_top12"].values[0]
                                gerçek_sınıf_label = label_mapping.get(gerçek_sınıf_encoded, "Bilinmeyen")
                                st.info(f"✅ Gerçek Sınıf: {gerçek_sınıf_label}")
                            else:
                                st.warning("CSV'de bu ID ile eşleşen kayıt bulunamadı.")
                        else:
                            st.warning("JSON'da 'id' bulunamadı. Gerçek sınıf gösterilemedi.")
                    else:
                        st.error(f"API Hatası: {response.text}")

    except Exception as e:
        st.error(f"JSON okuma hatası: {e}")
