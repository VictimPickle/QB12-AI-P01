import pandas as pd
from statsmodels.stats.weightstats import ttest_ind

print("is reading....")
divar = pd.read_csv("../00. Datasets/Divar.csv", low_memory=False)
print("read")
divar["transformable_credit"] = pd.to_numeric(divar["transformable_credit"], errors="coerce")
divar_filtered = divar[divar["transformable_credit"] > 0].copy()
low_cut = divar_filtered["transformable_credit"].quantile(0.01)
high_cut = divar_filtered["transformable_credit"].quantile(0.99)

divar_clean = divar_filtered[
	(divar_filtered["transformable_credit"] >= low_cut) & (divar_filtered["transformable_credit"] <= high_cut)].copy()

valid_truths = [True, "True", "true", 1, "1"]

features = ["has_pool", "has_barbecue", "has_jacuzzi", "has_sauna"]
unluxury_features = ["has_business_deed", "has_balcony", "has_elevator", "has_warehouse", "has_parking",
                     "has_water", "has_warm_water_provider", "has_electricity", "has_gas", "has_heating_system",
                     "has_cooling_system", "has_restroom", "has_security_guard"]

divar_clean["luxury"] = divar_clean[features].isin(valid_truths).any(axis=1)
divar_clean["unluxury"] = divar_clean[unluxury_features].isin(valid_truths).any(axis=1)

luxury_houses = divar_clean.loc[divar_clean["luxury"] == True]["transformable_credit"].dropna()
normal_houses = divar_clean.loc[divar_clean["luxury"] == False]["transformable_credit"].dropna()

unluxury_houses = divar_clean.loc[divar_clean["unluxury"] == True]["transformable_credit"].dropna()
unnormal_house = divar_clean.loc[divar_clean["unluxury"] == False]["transformable_credit"].dropna()

t_stat1, p_value_luxury, _ = ttest_ind(luxury_houses, normal_houses, usevar="unequal")
t_stat2, p_value_unluxury, _ = ttest_ind(unluxury_houses, unnormal_house, usevar="unequal")
print(f"number of luxury:{len(luxury_houses)} | mean luxury: {luxury_houses.mean()}")
print(f"number of normal houses: {len(normal_houses)} | mean normal: {normal_houses.mean()}")
print("......................................")
print(f"number of unluxury : {len(unluxury_houses)} | mean unluxury : {unluxury_houses.mean()}")
print(f"number of unnormal : {len(unnormal_house)} | mean unnormal : {unnormal_house.mean()}")

print(f"p value luxury houses: {p_value_luxury} |  t_stats luxury: {t_stat1}")
print(f"p value unluxury houses: {p_value_unluxury}| t_stats unluxury: {t_stat2}")
