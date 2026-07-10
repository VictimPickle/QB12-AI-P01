import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

divar = pd.read_csv("../00. Datasets/Divar.csv", low_memory=False)
valid_truths = [True, "True", "true"]

options = ['has_balcony', 'has_elevator', 'has_security_guard', 'has_barbecue', 'has_pool']
title = ["balcony_features", "elevator_feature", "security_feature", "barbecue_feature", "pool_feature"]
for i, y in enumerate(options):
	features = divar[divar[y].isin(valid_truths)]
	neighborhood = features["neighborhood_slug"].value_counts().nlargest(5)

	plt.figure(figsize=(10, 5))

	sns.barplot(x=neighborhood.values,
	            y=neighborhood.index,
	            hue=neighborhood.index,
	            palette="plasma",
				legend=False)

	plt.title(title[i])
	plt.xlabel("number of ads")
	plt.ylabel("neighborhood_names")

	plt.tight_layout()
	plt.show()
