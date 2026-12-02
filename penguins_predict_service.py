import pandas as pd

categorical = ['island', 'sex']
numerical = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
species = {0: 'Adelie', 1: 'Chinstrap', 2: 'Gentoo'}


def predict_single(penguin, dv, sc, model):
    df = pd.DataFrame([penguin], columns=categorical + numerical)
    df['sex'] = df['sex'].str.lower()
    df[numerical] = sc.transform(df[numerical])
    x = dv.transform(df.to_dict(orient='records'))
    prediction = int(model.predict(x)[0])
    return {'species': species[prediction], 'class': prediction}
