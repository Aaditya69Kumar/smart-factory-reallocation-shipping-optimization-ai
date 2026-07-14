import pandas as pd
import numpy as np
from simulator import run_simulation

def get_recommendations(product_name, city, state, region, ship_mode, model, encoders, factory_coords, mapping_df, df_context):
    """Rank factories using a 4-pillar weighted score: Speed, Distance, Profit, and Risk."""
    sim_df = run_simulation(product_name, city, state, region, ship_mode, model, encoders, factory_coords, mapping_df, df_context)
    
    # Factory Load (Operational Risk proxy)
    factory_load = df_context["Factory"].value_counts(normalize=True).to_dict()
    sim_df["Factory_Load"] = sim_df["Factory"].map(factory_load).fillna(0)
    
    # Profit Stability
    factory_profit = df_context.groupby("Factory")["Profit Margin"].mean().to_dict()
    sim_df["Avg_Factory_Profit"] = sim_df["Factory"].map(factory_profit)

    # Normalization
    def norm_desc(s): return (s.max() - s) / (s.max() - s.min() + 1e-9)
    def norm_asc(s): return (s - s.min()) / (s.max() - s.min() + 1e-9)

    sim_df["score"] = (norm_desc(sim_df["Predicted Lead Time"]) * 0.45 + 
                        norm_desc(sim_df["Distance (km)"]) * 0.30 + 
                        norm_asc(sim_df["Avg_Factory_Profit"]) * 0.20 + 
                        norm_desc(sim_df["Factory_Load"]) * 0.05)
    
    return sim_df.sort_values(by="score", ascending=False)
