import streamlit as st
import pandas as pd
import joblib
import os
from utils import load_model_assets
from recommender import get_recommendations

# Page Config
st.set_page_config(page_title="Nassau Candy Logistics Optimizer", layout="wide")

# Title and Description
st.title("🍬 Nassau Candy Logistics Optimizer")
st.markdown("Predict lead times and optimize factory-to-customer allocations using Machine Learning.")

# Load Assets
@st.cache_resource
def load_data():
    model, encoders = load_model_assets(model_path='models/trained_model.pkl', encoder_path='models/encoder.pkl')
    df_context = pd.read_csv('data/cleaned_dataset.csv')
    mapping_df = df_context[['Product Name', 'Factory']].drop_duplicates()
    factory_coords = df_context[['Factory', 'Factory_Latitude', 'Factory_Longitude']].drop_duplicates()
    return model, encoders, df_context, mapping_df, factory_coords

model, encoders, df_context, mapping_df, factory_coords = load_data()

# Build location options from the dataset
state_city_map = {}
for _, row in df_context[['State/Province', 'City']].dropna().drop_duplicates().iterrows():
    state = str(row['State/Province']).strip().title()
    city = str(row['City']).strip().title()
    state_city_map.setdefault(state, []).append(city)

for state in state_city_map:
    state_city_map[state] = sorted(set(state_city_map[state]))

state_options = sorted(state_city_map.keys())
default_state = "Texas" if "Texas" in state_options else state_options[0]
default_city = "Houston" if "Houston" in state_city_map.get(default_state, []) else (state_city_map.get(default_state, [])[0] if state_city_map.get(default_state) else "")

# Sidebar Inputs
st.sidebar.header("Scenario Parameters")
selected_product = st.sidebar.selectbox("Select Product", sorted(mapping_df['Product Name'].unique()))

state = st.sidebar.selectbox("State", state_options, index=state_options.index(default_state))
city_options = state_city_map.get(state, [])
city = st.sidebar.selectbox("City", city_options, index=city_options.index(default_city) if default_city in city_options else 0)

region = st.sidebar.selectbox("Region", encoders['Region'].classes_)
ship_mode = st.sidebar.selectbox("Ship Mode", encoders['Ship Mode'].classes_)

# Run Engine
if st.sidebar.button("Run Optimization"):
    results = get_recommendations(
        selected_product, city, state, region, ship_mode, 
        model, encoders, factory_coords, mapping_df, df_context
    )
    
    st.subheader(f"Recommendations for: {selected_product}")
    best_f = results.iloc[0]
    st.success(f"🏆 **Top Recommended Factory: {best_f['Factory']}** (Score: {best_f['score']:.2f})")
    
    display_cols = ['Factory', 'Distance (km)', 'Predicted Lead Time', 'score', 'Is Current']
    st.table(results[display_cols].rename(columns={'score': 'Recommendation Score'}))
    
    import plotly.express as px
    fig = px.bar(results, x='Factory', y='score', color='Factory', title="Factory Comparison Score")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Configure parameters in the sidebar and click 'Run Optimization' to see results.")
