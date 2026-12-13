import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression

dataset = fetch_california_housing(as_frame=True)
features = pd.DataFrame(dataset.data)
target = pd.DataFrame(dataset.target)

print(features.columns)
print(target.columns)
print(target.head(3))

mod = LinearRegression()
mod.fit(features, target)
predict = mod.predict(features)
# print(predict)
# plt.scatter(predict, target)
# plt.show()

