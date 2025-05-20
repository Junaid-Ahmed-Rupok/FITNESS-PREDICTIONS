import pandas as pd
import numpy as np
import joblib
import easygui
from sklearn.preprocessing import OrdinalEncoder

# load the necessary components
model = joblib.load('model.pkl')
features = joblib.load('feature.pkl')
original_encoder = joblib.load('encoder.pkl')

# create the modified encoder
def create_modified_encoder(original_encoder, features):
    original_cats = original_encoder.feature_names_in_
    model_cats = [f for f in original_cats if f in features]
    locations = [list(original_encoder.feature_names_in_).index(feature) for feature in model_cats]
    categories = [original_encoder.categories_[idx] for idx in locations]
    
    # creating the modified encoder
    modified_encoder = OrdinalEncoder(
        categories=categories
    )
    # training the modified encoder with dummy values
    dummy_values = [[categories[i][0] for i in range(len(categories))]]
    modified_encoder.fit(dummy_values)
    
    # store the names in the modified encoder
    modified_encoder.feature_names_in_ = np.array(model_cats)
    return modified_encoder

modified_encoder = create_modified_encoder(original_encoder, features)
joblib.dump(modified_encoder, 'modified_encoder.pkl')

# input dictionary
def input_dict():
    data = {}
    
    for feature in features:
        if feature in modified_encoder.feature_names_in_:
            idx = list(modified_encoder.feature_names_in_).index(feature)
            categories = modified_encoder.categories_[idx]
            choice = easygui.choicebox(f"Select {feature}:", choices=categories)
            data[feature] = choice if choice else categories[0]
        else:
            value = easygui.enterbox(f"Enter {feature}:")
            data[feature] = float(value) if value else 0.0
    
    return data


# new prediction
def predictor(user_dict):
    df = pd.DataFrame([user_dict])
    df = df[features]
    
    # encoding the categorical values
    df[modified_encoder.feature_names_in_] = modified_encoder.transform(df[modified_encoder.feature_names_in_])
    
    predictions = model.predict(df)
    return predictions[0]

p = predictor(input_dict())
easygui.msgbox(f"The predicted rating of the phone for the the given input is {p}")