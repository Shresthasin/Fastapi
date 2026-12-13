from fastapi import FastAPI
import pandas as pd
import pickle as pk
from typing import Literal

app = FastAPI()

with open("../Models/salary.pickle", "rb") as f:
    model = pk.load(f)

with open("../Models/Covid_Classification.pickle", "rb") as f:
    covid_model = pk.load(f)


@app.get("/")
def read_root(age: int, exp: float, b: bool, m: bool, p: bool):

    data = {"Age": [age], "Years of Experience": [exp],
            "Bachelor's": [b], "Master's": [m], "PhD": [p]}
    df = pd.DataFrame(data)
    result = round(model.predict(df)[0], 2)
    return {"Predicted salary": result}


@app.get("/covid")
def read_covid(Cough_symptoms: bool, Fever: bool, Sore_throat: bool, Shortness_of_breath: bool, Headache: bool, Known_contact: Literal["Abroad", "Contact with confirmed", "Other"]):

    if Known_contact == 'Abroad':
        Known_contact = 0
    elif Known_contact == 'Contact with confirmed':
        Known_contact = 1
    else:
        Known_contact = 2

    data = {'Cough_symptoms': [Cough_symptoms], 'Fever': [Fever], 'Sore_throat': [Sore_throat], 'Shortness_of_breath': [
        Shortness_of_breath], 'Headache': [Headache], 'Known_contact': [Known_contact]}
    df = pd.DataFrame(data)
    result = covid_model.predict(df)[0]
    if result == 1:
        result = 'Yes'
    else:
        result = 'No'

    return {"Covid Prediction": result}
