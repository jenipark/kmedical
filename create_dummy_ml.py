import joblib
import numpy as np

# This list must exactly match the list in the app's fallback function
feature_cols = [
    'distance_km', 'rating', 'reviews_count', 'is_night_open',
    'spec_internal_medicine', 'spec_dermatology', 
    'spec_orthopedics', 'spec_emergency',
    'spec_ent', 'spec_obgyn', 'spec_pediatrics', 'lang_ko', 'lang_en', 'lang_fil',
    'lang_vi', 'lang_zh', 'lang_ru', 'lang_ne', 'lang_ja', 'lang_uz',
    'symptom_category_dermatology', 'symptom_category_emergency',
    'symptom_category_ent', 'symptom_category_internal_medicine',
    'symptom_category_obgyn', 'symptom_category_orthopedics',
    'symptom_category_pediatrics', 'user_language_en', 'user_language_fil',
    'user_language_ja', 'user_language_ko', 'user_language_ne',
    'user_language_ru', 'user_language_uz', 'user_language_vi',
    'user_language_zh'
]

class DummyModel:
    # A model that always predicts a neutral probability (0.5) to keep the app working
    def predict_proba(self, X):
        return np.array([[0.5, 0.5]] * len(X))

# Save the dummy files
joblib.dump(DummyModel(), "model.joblib")
joblib.dump(feature_cols, "feature_cols.joblib")

print("Successfully created dummy files: model.joblib and feature_cols.joblib")