# Hispanic-Heritage-Month-
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from scipy.optimize import minimize_scalar

# Sample DataFrame (replace with actual data)
data = {
    'Year': np.arange(1950, 2021),
    'Brazil': np.random.rand(71) * 1000,
    'Mexico': np.random.rand(71) * 1000,
    'Argentina': np.random.rand(71) * 1000,
}

df = pd.DataFrame(data)

# Streamlit UI
st.title("Latin American Socio-Economic Analysis")
indicator = st.selectbox("Select Indicator", ["Population", "Unemployment Rate", "Education Level", "Life Expectancy", "Average Wealth", "Average Income", "Birth Rate", "Immigration", "Murder Rate"])

# Polynomial Regression Model
degree = st.slider("Select Polynomial Degree", 3, 6, 3)
poly = PolynomialFeatures(degree)
X_poly = poly.fit_transform(df['Year'].values.reshape(-1, 1))
model = LinearRegression()
model.fit(X_poly, df['Brazil'].values)
df['Prediction'] = model.predict(X_poly)

# Plotting
fig = px.scatter(df, x='Year', y='Brazil', title=f'{indicator} Over Time')
fig.add_scatter(x=df['Year'], y=df['Prediction'], mode='lines', name='Polynomial Fit')
st.plotly_chart(fig)

# Function Analysis
st.subheader("Function Analysis")
st.write(f"Equation: y = {' + '.join([f'{coef:.2f}x^{i}' for i, coef in enumerate(model.coef_)])}")
st.write(f"Mean Squared Error: {mean_squared_error(df['Brazil'], df['Prediction']):.2f}")

# Extrapolation
years_ahead = st.number_input("Years to Extrapolate", min_value=1, max_value=100, value=10)
future_years = np.arange(2021, 2021 + years_ahead)
future_X_poly = poly.transform(future_years.reshape(-1, 1))
future_predictions = model.predict(future_X_poly)

# Plot Future Predictions
fig_future = px.line(x=future_years, y=future_predictions, title=f'{indicator} Future Predictions')
st.plotly_chart(fig_future)
