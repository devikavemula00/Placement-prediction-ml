import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Year': [2021, 2022, 2023, 2024, 2025],
    'Students': [120, 140, 150, 180, 200],
    'Placed': [85, 110, 125, 155, 175],
    'Avg_Package_LPA': [3.5, 4.2, 4.8, 5.5, 6.2]
}
df = pd.DataFrame(data)
df['Placement_%'] = (df['Placed'] / df['Students']) * 100

X = df[['Year']]
y = df['Placed']
model = LinearRegression()
model.fit(X, y)
prediction = model.predict([[2026], [2027]])
print("2026 Placed:", int(prediction[0]))
print("2027 Placed:", int(prediction[1]))
