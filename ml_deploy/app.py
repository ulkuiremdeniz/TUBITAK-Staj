from fastapi import FastAPI
import joblib
import numpy as np

model = joblib.load('best_pipeline.pkl')


class_names = np.array(['Automotive Service Shops', 'Department Stores', 'Drug Stores and Pharmacies',
                        'Eating Places and Restaurants','Fast Food Restaurants','Grocery Stores, Supermarkets',
                        'Miscellaneous Food Stores','Money Transfer','Service Stations','Taxicabs and Limousines',
                        'Tolls and Bridge Fees','Wholesale Clubs'])

app = FastAPI()


feature_order = [ "amount", "card_number", "cvv", "num_cards_issued", "credit_limit",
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
                  "part_of_day_öğleden sonra"]




@app.get('/')
def read_root():
    return {'message': 'ML model API'}

@app.post('/predict')
def predict(data: dict):
    features = np.array([data['features'][f] for f in feature_order]).reshape(1, -1)
    prediction = model.predict(features)
    class_name = class_names[prediction][0]
    return {'predicted_class': class_name}
