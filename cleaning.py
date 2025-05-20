import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OrdinalEncoder

def training(read_csv):
    df = pd.read_csv(read_csv)
    
    # dropping the unnamed column
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
       
    # handling the weight feature
    df['Weight'] = df['Weight'].str.replace(r'[A-Za-z\+\=\-\_\<\>\&\*]', '', regex=True)
    df = df.apply(
        lambda cols: cols.apply(
            lambda cell: np.mean([float(item) for item in cell.split()]) if pd.notna(cell) and ' ' in cell
            else float(cell) if pd.notna(cell)
            else cell
        )
        if cols.name == 'Weight'
        else cols
    )
    
    # handling the missing values
    if df.isna().sum().sum() > 0:
        df = df.apply(
            lambda cols: cols.fillna(cols.mean()) if np.issubdtype(cols.dtype, np.number)
            else cols.fillna(cols.mode()[0])
        )
    
    # handling the duplicates
    df = df.drop_duplicates()
    
    # handling the categorical values
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    encode = OrdinalEncoder()
    df[categorical_features] = encode.fit_transform(df[categorical_features])
    joblib.dump(encode, 'encoder.pkl')
    
    return df
    

cleaned_dataframe = training(r"C:\Users\JUNAID AHMED\Downloads\datasets\important datasets\fitness_data.csv")
joblib.dump(cleaned_dataframe, 'cleaned_dataframe.pkl')