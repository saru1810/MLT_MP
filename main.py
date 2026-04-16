from src.preprocessing import load_and_preprocess
from src.model import train_model
from src.evaluate import evaluate_model
import seaborn as sns

import matplotlib.pyplot as plt

# Step 1: Load Data
df = load_and_preprocess("data/data.csv")

# Step 2: Train Model
model, X_test, y_test = train_model(df)

# Step 3: Evaluate
y_pred = evaluate_model(model, X_test, y_test)

# Step 4: Visualization
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.title("Demand Forecasting")
plt.show()

import matplotlib.pyplot as plt

# Graph 1: Demand vs Hour
plt.figure()
df.groupby('hour')['passengers'].mean().plot()
plt.xlabel("Hour of Day")
plt.ylabel("Average Passengers")
plt.title("Passenger Demand vs Hour")
plt.show()

# Graph 2: Weekend vs Weekday
plt.figure()
df.groupby('is_weekend')['passengers'].mean().plot(kind='bar')
plt.xlabel("0 = Weekday, 1 = Weekend")
plt.ylabel("Average Passengers")
plt.title("Weekend vs Weekday Demand")
plt.show()

# Graph 3: Temperature vs Passengers
plt.figure()
plt.scatter(df['temperature'], df['passengers'])
plt.xlabel("Temperature")
plt.ylabel("Passengers")
plt.title("Temperature vs Passenger Demand")
plt.show()