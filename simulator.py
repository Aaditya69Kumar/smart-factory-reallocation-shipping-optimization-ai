import pandas as pd
from utils import calculate_haversine


def _encode_with_fallback(encoder, value, fallback=None):
    """Encode a categorical value, falling back to the first known class when needed."""
    if value is None:
        value = fallback

    classes = list(encoder.classes_)
    if fallback is None:
        fallback = classes[0] if classes else None

    value_str = str(value).strip()
    if value_str in classes:
        return encoder.transform([value_str])[0]

    normalized_classes = {str(cls).strip().lower(): cls for cls in classes}
    if value_str.lower() in normalized_classes:
        return encoder.transform([normalized_classes[value_str.lower()]])[0]

    return encoder.transform([fallback])[0]


def run_simulation(product_name, city, state, region, ship_mode, model, encoders, factory_coords, current_mapping, df_context):
    """Simulates lead times for a product across all factories."""
    results = []

    city_key = str(city).strip().lower()
    state_key = str(state).strip().lower()
    cust_loc = df_context[(df_context['City'].astype(str).str.strip().str.lower() == city_key) & (df_context['State/Province'].astype(str).str.strip().str.lower() == state_key)].head(1)
    c_lat, c_lon = (cust_loc['Cust_Latitude'].values[0], cust_loc['Cust_Longitude'].values[0]) if not cust_loc.empty else (df_context['Cust_Latitude'].mean(), df_context['Cust_Longitude'].mean())

    product_mapping = current_mapping[
        current_mapping['Product Name'].astype(str).str.strip().str.casefold() == str(product_name).strip().casefold()
    ]
    current_f = product_mapping['Factory'].values[0] if not product_mapping.empty else None

    for _, row in factory_coords.iterrows():
        dist = calculate_haversine(row['Factory_Latitude'], row['Factory_Longitude'], c_lat, c_lon)
        input_df = pd.DataFrame([{
            'Factory': encoders['Factory'].transform([row['Factory']])[0],
            'Region': _encode_with_fallback(encoders['Region'], region),
            'Ship Mode': _encode_with_fallback(encoders['Ship Mode'], ship_mode),
            'Distance_km': dist,
            'Order Month': 6,
            'Order Weekday': 2,
            'Profit Margin': 0.66,
            'Units': 10,
        }])
        pred_lt = model.predict(input_df)[0]
        results.append({'Factory': row['Factory'], 'Distance (km)': dist, 'Predicted Lead Time': pred_lt, 'Is Current': (row['Factory'] == current_f) if current_f is not None else False})

    return pd.DataFrame(results)
