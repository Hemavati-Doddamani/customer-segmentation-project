# Customer Segmentation Project

## Overview
This project groups customers based on their purchase behaviour and basic customer information.

The main features used for clustering are:
- Annual income
- Purchase frequency
- Total spend
- Website visits

## Method
I used K-Means clustering with Python and scikit-learn. The number of clusters was selected by comparing silhouette scores for k = 2 to 6.

Best k from this dataset: **2**
Silhouette score: **0.515**

## Files
- `customer_data.csv` - input customer data
- `segmentation.py` - clustering and analysis code
- `customer_segmented_data.csv` - output with cluster and segment labels

## Main observations
The segments can be used to identify:
- Budget customers who need value-focused offers
- Regular customers who may respond to loyalty campaigns
- Premium customers who may be suitable for higher-value products and personalized offers

## Tools
Python, Pandas, NumPy, Scikit-learn
