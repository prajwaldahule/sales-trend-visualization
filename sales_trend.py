# Sales Trend Visualization
# internship project 2 - data analytics
# Prajwal Jitendra Dahule | CITS1288

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


# loading the dataset
df = pd.read_csv('sales_data.csv')
print("data loaded successfully")
print("shape:", df.shape)
print(df.head())


# ------- data cleaning -------

df['Date'] = pd.to_datetime(df['Date'])

# getting month and week from date
df['Month'] = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.strftime('%B')
df['Week'] = df['Date'].dt.isocalendar().week

# check nulls
print("\nchecking null values:")
print(df.isnull().sum())

# no nulls, removing duplicates just to be safe
df.drop_duplicates(inplace=True)
print("total records after cleaning:", len(df))


# ------- basic analysis -------

total_sales = df['Total_Sales'].sum()
total_units = df['Units_Sold'].sum()
avg_monthly = df.groupby('Month')['Total_Sales'].sum().mean()

print(f"\ntotal sales for 6 months: Rs.{total_sales}")
print(f"total units sold: {total_units}")
print(f"average monthly sales: Rs.{avg_monthly:.0f}")

# monthly sales
monthly_sales = df.groupby(['Month', 'Month_Name'])['Total_Sales'].sum().reset_index()
monthly_sales = monthly_sales.sort_values('Month')

# category wise
category_sales = df.groupby('Category')['Total_Sales'].sum().sort_values(ascending=False)

# product wise
product_sales = df.groupby('Product')['Total_Sales'].sum().sort_values(ascending=False)

# region wise
region_sales = df.groupby('Region')['Total_Sales'].sum().sort_values(ascending=False)

# salesperson wise
person_sales = df.groupby('Salesperson')['Total_Sales'].sum().sort_values(ascending=False)

print("\nmonthly sales:")
print(monthly_sales[['Month_Name', 'Total_Sales']])

print("\ncategory wise sales:")
print(category_sales)

print("\ntop products:")
print(product_sales.head())

print("\nregion wise:")
print(region_sales)


# ------- visualizations -------

fig, axes = plt.subplots(3, 2, figsize=(16, 18))
fig.suptitle('Sales Trend Visualization - 2024', fontsize=18, fontweight='bold')

month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
colors = ['#4472C4', '#ED7D31', '#A9D18E', '#FF6B6B', '#9C27B0', '#00BCD4']

# chart 1 - monthly sales trend
ax1 = axes[0, 0]
ax1.plot(month_labels, monthly_sales['Total_Sales'].values,
         marker='o', color='#4472C4', linewidth=2.5, markersize=8)
ax1.fill_between(range(6), monthly_sales['Total_Sales'].values,
                 alpha=0.12, color='#4472C4')
for i, v in enumerate(monthly_sales['Total_Sales'].values):
    ax1.text(i, v + 15000, f'Rs.{v//1000}K', ha='center', fontsize=8, color='#4472C4')
ax1.set_title('Monthly Sales Trend')
ax1.set_ylabel('Total Sales (Rs.)')
ax1.set_xticks(range(6))
ax1.set_xticklabels(month_labels)
ax1.grid(True, linestyle='--', alpha=0.4)

# chart 2 - category wise bar chart
ax2 = axes[0, 1]
bars = ax2.bar(category_sales.index, category_sales.values,
               color=['#4472C4', '#ED7D31'], edgecolor='white')
ax2.set_title('Sales by Category')
ax2.set_ylabel('Total Sales (Rs.)')
for bar, val in zip(bars, category_sales.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20000,
             f'Rs.{val//1000}K', ha='center', fontsize=10, fontweight='bold')
ax2.grid(True, axis='y', linestyle='--', alpha=0.4)

# chart 3 - top 5 products
ax3 = axes[1, 0]
top5 = product_sales.head(5)
ax3.barh(top5.index, top5.values, color=colors[:5])
ax3.set_title('Top 5 Products by Sales')
ax3.set_xlabel('Total Sales (Rs.)')
for i, v in enumerate(top5.values):
    ax3.text(v + 5000, i, f'Rs.{v//1000}K', va='center', fontsize=8)
ax3.grid(True, axis='x', linestyle='--', alpha=0.4)

# chart 4 - region wise pie chart
ax4 = axes[1, 1]
ax4.pie(region_sales.values, labels=region_sales.index,
        autopct='%1.1f%%', colors=colors,
        startangle=90, wedgeprops={'edgecolor': 'white'})
ax4.set_title('Region Wise Sales Distribution')

# chart 5 - salesperson performance
ax5 = axes[2, 0]
bars2 = ax5.bar(person_sales.index, person_sales.values,
                color=['#4472C4', '#ED7D31', '#A9D18E', '#FF6B6B'])
ax5.set_title('Salesperson Performance')
ax5.set_ylabel('Total Sales (Rs.)')
for bar, val in zip(bars2, person_sales.values):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10000,
             f'Rs.{val//1000}K', ha='center', fontsize=9, fontweight='bold')
ax5.grid(True, axis='y', linestyle='--', alpha=0.4)

# chart 6 - monthly units sold vs sales (dual axis)
ax6 = axes[2, 1]
monthly_units = df.groupby('Month')['Units_Sold'].sum().values
ax6_twin = ax6.twinx()
ax6.bar(month_labels, monthly_units, color='#A9D18E', alpha=0.7, label='Units Sold')
ax6_twin.plot(month_labels, monthly_sales['Total_Sales'].values,
              marker='s', color='#ED7D31', linewidth=2, label='Total Sales')
ax6.set_title('Units Sold vs Total Sales')
ax6.set_ylabel('Units Sold', color='#A9D18E')
ax6_twin.set_ylabel('Total Sales (Rs.)', color='#ED7D31')
ax6.grid(True, linestyle='--', alpha=0.3)
p1 = mpatches.Patch(color='#A9D18E', label='Units Sold')
p2 = mpatches.Patch(color='#ED7D31', label='Total Sales')
ax6.legend(handles=[p1, p2], loc='upper left')

plt.tight_layout()
plt.savefig('sales_visualizations.png', dpi=150, bbox_inches='tight')
plt.show()
print("charts saved as sales_visualizations.png")


# ------- prediction model -------

# predicting next month sales using linear regression
X = monthly_sales['Month'].values.reshape(-1, 1)
y = monthly_sales['Total_Sales'].values

model = LinearRegression()
model.fit(X, y)

july_pred = model.predict([[7]])[0]
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

print(f"\nprediction model results:")
print(f"R2 score: {r2:.4f}")
print(f"MAE: Rs.{mae:.0f}")
print(f"predicted sales for July 2024: Rs.{july_pred:.0f}")

# prediction chart
fig2, ax = plt.subplots(figsize=(9, 5))
ax.scatter(X, y, color='#4472C4', s=80, zorder=5, label='Actual Sales')
ax.plot(X, y_pred, color='#ED7D31', linewidth=2, label='Regression Line')
ax.scatter([7], [july_pred], color='green', s=150, zorder=6, marker='*',
           label=f'July Prediction: Rs.{july_pred:.0f}')
ax.set_title('Sales Prediction for Next Month')
ax.set_xlabel('Month')
ax.set_ylabel('Total Sales (Rs.)')
ax.set_xticks(range(1, 8))
ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul(pred)'])
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('sales_prediction.png', dpi=150, bbox_inches='tight')
plt.show()
print("prediction chart saved")


# final summary
print("\n--- Final Summary ---")
print(f"total records analyzed: {len(df)}")
print(f"total sales (6 months): Rs.{total_sales}")
print(f"total units sold: {total_units}")
print(f"best performing category: {category_sales.idxmax()}")
print(f"top product: {product_sales.idxmax()}")
print(f"best region: {region_sales.idxmax()}")
print(f"top salesperson: {person_sales.idxmax()}")
print(f"july 2024 prediction: Rs.{july_pred:.0f}")
