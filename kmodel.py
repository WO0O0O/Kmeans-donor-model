# Import necessary libraries
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)


raisely_data = pd.read_csv('csv here')
raisely_data.head()

#########################################################

print(raisely_data.info())

#########################################################

print("Dataset information")
print(f"Number of rows: {raisely_data.shape[0]}")
print(f"Number of columns: {raisely_data.shape[1]}")

# missing values
missing_vals = raisely_data.isnull().sum()
print("\nMissing values:")
print(missing_vals)

#########################################################

columns_to_keep = [
    'Id',
    'First Name',
    'Last Name',
    'Includes Gift Aid', # donor pays for gift aid
    'Processing', # one off or recurring
    'Method type', # payment method
    'Date',
    'Donation Total',
    'Raisely Fee', #donor pays for raisely fee
    'Total',
    'Net', # can be 0 if payment not gone through
    'Profile Path', #event on raisely
    'Message',
    'Profile Uuid'
]

# new, cleaned data
data_cleaned = raisely_data[columns_to_keep].copy()

print("Cleaned Data")
data_cleaned.info()

#########################################################

# convert date to datetime objects

data_cleaned['Date'] = pd.to_datetime(data_cleaned['Date'])

print(data_cleaned.info())

#########################################################



# --- Step 1: Create helper columns on the transaction-level data ---
data_cleaned['full_name'] = data_cleaned['First Name'].str.strip().str.lower() + ' ' + data_cleaned['Last Name'].str.strip().str.lower()
data_cleaned['donor_id'] = pd.factorize(data_cleaned['full_name'])[0]
data_cleaned['covered_raisely_fee'] = data_cleaned['Raisely Fee'] > 0

# --- Step 2: Aggregate data to the donor level ---
print("\nCreating the final 'donor_df'...")
donor_df = data_cleaned.groupby('donor_id').agg(
    # Donation statistics using the 'Total' column
    total_donation_amount=('Total', 'sum'),
    num_donations=('Total', 'count'),
    avg_donation_amount=('Total', 'mean'),
    largest_single_donation=('Total', 'max'),

    # Recency and Tenure
    date_of_last_donation=('Date', 'max'),
    date_of_first_donation=('Date', 'min'),

    # Custom behavioral features
    ever_covered_fees=('covered_raisely_fee', 'any'),
    is_recurring_donor=('Processing', lambda x: (x == 'RECURRING').any()),

    # Demographic info
    first_name=('First Name', 'first'),
    last_name=('Last Name', 'first')
).reset_index()

# --- Step 3: Add time-based features ---
today = datetime.now()
donor_df['days_since_last_donation'] = (today - donor_df['date_of_last_donation']).dt.days
donor_df['donor_tenure_days'] = (today - donor_df['date_of_first_donation']).dt.days

# --- Step 4: Final Data Cleaning - Remove zero-donation profiles ---
print(f"Number of donor profiles before cleaning: {len(donor_df)}")
donor_df = donor_df[donor_df['total_donation_amount'] > 0].copy()
print(f"Number of donor profiles after cleaning: {len(donor_df)}")


#########################################################


# --- Final Check ---
print("\nFinal, cleaned donor-level DataFrame ('donor_df'):")
print(donor_df.head())

#########################################################

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# --- Step 5: Prepare Data for Segmentation ---
features_for_segmentation = [
    'total_donation_amount',
    'num_donations',
    'avg_donation_amount',
    'days_since_last_donation',
    'donor_tenure_days',
    'is_recurring_donor',
    'ever_covered_fees'
]

# Create new DataFrame with just these features
segmentation_df = donor_df[features_for_segmentation]

# --- Step 6: Scale the Data ---
scaler = StandardScaler()
scaled_df = scaler.fit_transform(segmentation_df)

# --- Step 7: Find the Optimal Number of Clusters (The "Elbow Method") ---
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_df)
    inertia.append(kmeans.inertia_)

# Plot the results to find the "elbow"
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.show()

# --- Step 8: Apply K-Means Clustering ---
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans.fit(scaled_df)

# Add the cluster labels back to your main donor DataFrame
donor_df['segment'] = kmeans.labels_

# --- Step 9: Analyse and Name Your Segments ---
print("\n--- Analysing Donor Segments ---")
# This tells you the "personality" of each group.
segment_analysis = donor_df.groupby('segment')[features_for_segmentation].mean()
print(segment_analysis)


#########################################################

# --- Step 10: Label and Analyse the Segments ---

# 1. Create a dictionary to map the segment numbers to descriptive names.
segment_names = {
    0: 'Loyal Recurring Givers',
    1: 'Lapsed Donors',
    2: 'High-Value Major Donors',
    3: 'Engaged One-Time Donors'
}

# 2. Create a new 'segment_name' column using the map.
donor_df['segment_name'] = donor_df['segment'].map(segment_names)

# 3. Analyse the size and value of each segment.
print("--- Segment Analysis ---")
print("\nNumber of donors in each segment:")
print(donor_df['segment_name'].value_counts())

print("\nAverage values for each segment:")
# Display the analysis table again for reference.
print(donor_df.groupby('segment_name')[features_for_segmentation].mean().round(2))

# 4. Final check of the DataFrame with the new labels.
print("\nDataFrame with final segment labels:")
print(donor_df[['donor_id', 'first_name', 'last_name', 'total_donation_amount', 'segment_name']].head())

#########################################################

import matplotlib.pyplot as plt
import seaborn as sns

# Set the visual style for the plots
sns.set_style("whitegrid")

# --- Chart 1: How many donors are in each segment? ---
plt.figure(figsize=(10, 6))
# Updated to follow new seaborn best practice for palettes
sns.countplot(x='segment_name', data=donor_df, order=donor_df['segment_name'].value_counts().index, palette='viridis', hue='segment_name', legend=False)
plt.title('Number of Donors in Each Segment', fontsize=16)
plt.xlabel('Segment Name', fontsize=12)
plt.ylabel('Number of Donors', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()


# --- Chart 2: Comparing Segments Across Key Metrics ---
fig, axes = plt.subplots(1, 3, figsize=(20, 7))
fig.suptitle('Comparing Average Segment Characteristics', fontsize=20)

# Plot 1: Average Total Donation
# Updated to follow new seaborn best practice for palettes
sns.barplot(ax=axes[0], x='segment_name', y='total_donation_amount', data=donor_df, palette='plasma', order=segment_names.values(), hue='segment_name', legend=False)
axes[0].set_title('Average Total Donation Amount')
axes[0].set_xlabel('')
axes[0].set_ylabel('Amount (£)')
axes[0].tick_params(axis='x', rotation=45)


# Plot 2: Average Days Since Last Donation
# Updated to follow new seaborn best practice for palettes
sns.barplot(ax=axes[1], x='segment_name', y='days_since_last_donation', data=donor_df, palette='plasma', order=segment_names.values(), hue='segment_name', legend=False)
axes[1].set_title('Average Days Since Last Donation (Recency)')
axes[1].set_xlabel('')
axes[1].set_ylabel('Days')
axes[1].tick_params(axis='x', rotation=45)


# Plot 3: Average Number of Donations
# Updated to follow new seaborn best practice for palettes
sns.barplot(ax=axes[2], x='segment_name', y='num_donations', data=donor_df, palette='plasma', order=segment_names.values(), hue='segment_name', legend=False)
axes[2].set_title('Average Number of Donations')
axes[2].set_xlabel('')
axes[2].set_ylabel('Count')
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()


# --- Chart 3: Total Financial Contribution of Each Segment ---
# This chart shows the sum of all donations from each group.
plt.figure(figsize=(10, 6))

# Calculate the total donation amount for each segment
segment_totals = donor_df.groupby('segment_name')['total_donation_amount'].sum().sort_values(ascending=False)

# Create the bar plot
sns.barplot(x=segment_totals.index, y=segment_totals.values, palette='magma', hue=segment_totals.index, legend=False)
plt.title('Total Donation Amount per Segment', fontsize=16)
plt.xlabel('Segment Name', fontsize=12)
plt.ylabel('Total Donations (£)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

#########################################################