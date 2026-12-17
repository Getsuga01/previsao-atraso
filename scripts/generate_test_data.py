"""Generate synthetic test data matching Olist schema for development/testing."""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

np.random.seed(42)

# Number of rows for each dataset
N_ORDERS = 1000
N_CUSTOMERS = 500
N_SELLERS = 100
N_PRODUCTS = 200
N_GEO = 500

# Generate date range
start_date = datetime(2016, 1, 1)
end_date = datetime(2018, 8, 31)

def random_date(start, end):
    return start + timedelta(days=np.random.randint(0, (end - start).days))

# 1. olist_orders_dataset.csv
order_ids = [f"order_{i:06d}" for i in range(N_ORDERS)]
customer_ids = [f"customer_{np.random.randint(0, N_CUSTOMERS):06d}" for _ in range(N_ORDERS)]
order_status = np.random.choice(['delivered', 'shipped', 'canceled', 'invoiced', 'processing', 'unavailable'], N_ORDERS, p=[0.7, 0.1, 0.05, 0.05, 0.05, 0.05])
order_purchase_timestamp = [random_date(start_date, end_date) for _ in range(N_ORDERS)]
order_approved_at = [d + timedelta(hours=np.random.randint(1, 48)) for d in order_purchase_timestamp]
order_delivered_carrier_date = [d + timedelta(days=np.random.randint(1, 5)) for d in order_approved_at]
order_delivered_customer_date = [d + timedelta(days=np.random.randint(1, 15)) for d in order_delivered_carrier_date]
order_estimated_delivery_date = [d + timedelta(days=np.random.randint(5, 20)) for d in order_purchase_timestamp]

orders_df = pd.DataFrame({
    'order_id': order_ids,
    'customer_id': customer_ids,
    'order_status': order_status,
    'order_purchase_timestamp': order_purchase_timestamp,
    'order_approved_at': order_approved_at,
    'order_delivered_carrier_date': order_delivered_carrier_date,
    'order_delivered_customer_date': order_delivered_customer_date,
    'order_estimated_delivery_date': order_estimated_delivery_date,
})

# 2. olist_customers_dataset.csv
customer_ids_unique = [f"customer_{i:06d}" for i in range(N_CUSTOMERS)]
customer_unique_ids = [f"cust_{np.random.randint(100000, 999999)}" for _ in range(N_CUSTOMERS)]
customer_zip_code_prefix = np.random.randint(10000, 99999, N_CUSTOMERS)
customer_city = [f"city_{np.random.randint(0, 100)}" for _ in range(N_CUSTOMERS)]
customer_state = np.random.choice(['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'GO', 'PE', 'CE'], N_CUSTOMERS)

customers_df = pd.DataFrame({
    'customer_id': customer_ids_unique,
    'customer_unique_id': customer_unique_ids,
    'customer_zip_code_prefix': customer_zip_code_prefix,
    'customer_city': customer_city,
    'customer_state': customer_state,
})

# 3. olist_sellers_dataset.csv
seller_ids = [f"seller_{i:06d}" for i in range(N_SELLERS)]
seller_zip_code_prefix = np.random.randint(10000, 99999, N_SELLERS)
seller_city = [f"seller_city_{np.random.randint(0, 50)}" for _ in range(N_SELLERS)]
seller_state = np.random.choice(['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'GO', 'PE', 'CE'], N_SELLERS)

sellers_df = pd.DataFrame({
    'seller_id': seller_ids,
    'seller_zip_code_prefix': seller_zip_code_prefix,
    'seller_city': seller_city,
    'seller_state': seller_state,
})

# 4. olist_products_dataset.csv
product_ids = [f"prod_{i:06d}" for i in range(N_PRODUCTS)]
categories = ['bed_bath_table', 'health_beauty', 'sports_leisure', 'furniture_decor', 'computers_accessories',
              'housewares', 'watches_gifts', 'telephony', 'auto', 'toys', 'cool_stuff', 'perfumery',
              'baby', 'stationery', 'pet_shop', 'garden_tools', 'home_appliances', 'books', 'cds_dvds', 'fashion']
product_category = np.random.choice(categories, N_PRODUCTS)
product_name_length = np.random.randint(10, 100, N_PRODUCTS)
product_description_length = np.random.randint(50, 500, N_PRODUCTS)
product_photos_qty = np.random.randint(1, 10, N_PRODUCTS)
product_weight_g = np.random.randint(100, 5000, N_PRODUCTS)
product_length_cm = np.random.randint(10, 100, N_PRODUCTS)
product_height_cm = np.random.randint(5, 50, N_PRODUCTS)
product_width_cm = np.random.randint(10, 80, N_PRODUCTS)

products_df = pd.DataFrame({
    'product_id': product_ids,
    'product_category_name': product_category,
    'product_name_lenght': product_name_length,
    'product_description_lenght': product_description_length,
    'product_photos_qty': product_photos_qty,
    'product_weight_g': product_weight_g,
    'product_length_cm': product_length_cm,
    'product_height_cm': product_height_cm,
    'product_width_cm': product_width_cm,
})

# 5. olist_order_items_dataset.csv
order_items = []
for order_id in order_ids:
    n_items = np.random.randint(1, 4)
    for i in range(n_items):
        order_items.append({
            'order_id': order_id,
            'order_item_id': i + 1,
            'product_id': np.random.choice(product_ids),
            'seller_id': np.random.choice(seller_ids),
            'shipping_limit_date': random_date(start_date, end_date),
            'price': round(np.random.uniform(10, 500), 2),
            'freight_value': round(np.random.uniform(5, 100), 2),
        })
order_items_df = pd.DataFrame(order_items)

# 6. olist_order_payments_dataset.csv
payments = []
for order_id in order_ids:
    n_payments = np.random.randint(1, 3)
    for i in range(n_payments):
        payments.append({
            'order_id': order_id,
            'payment_sequential': i + 1,
            'payment_type': np.random.choice(['credit_card', 'boleto', 'voucher', 'debit_card']),
            'payment_installments': np.random.randint(1, 12),
            'payment_value': round(np.random.uniform(10, 1000), 2),
        })
payments_df = pd.DataFrame(payments)

# 7. olist_order_reviews_dataset.csv
review_ids = [f"review_{i:06d}" for i in range(N_ORDERS)]
review_scores = np.random.randint(1, 6, N_ORDERS)
review_comment_title = [f"Comment {i}" if np.random.random() > 0.5 else "" for i in range(N_ORDERS)]
review_comment_message = [f"Message {i}" if np.random.random() > 0.5 else "" for i in range(N_ORDERS)]
review_creation_date = [random_date(start_date, end_date) for _ in range(N_ORDERS)]
review_answer_timestamp = [d + timedelta(days=np.random.randint(0, 5)) for d in review_creation_date]

reviews_df = pd.DataFrame({
    'review_id': review_ids,
    'order_id': order_ids,
    'review_score': review_scores,
    'review_comment_title': review_comment_title,
    'review_comment_message': review_comment_message,
    'review_creation_date': review_creation_date,
    'review_answer_timestamp': review_answer_timestamp,
})

# 8. olist_geolocation_dataset.csv
geo_zip_prefix = np.random.randint(10000, 99999, N_GEO)
geo_lat = np.random.uniform(-33.0, 5.0, N_GEO)
geo_lng = np.random.uniform(-73.0, -34.0, N_GEO)
geo_city = [f"geo_city_{i}" for i in range(N_GEO)]
geo_state = np.random.choice(['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'GO', 'PE', 'CE'], N_GEO)

geolocation_df = pd.DataFrame({
    'geolocation_zip_code_prefix': geo_zip_prefix,
    'geolocation_lat': geo_lat,
    'geolocation_lng': geo_lng,
    'geolocation_city': geo_city,
    'geolocation_state': geo_state,
})

# 9. product_category_name_translation.csv
translations = {
    'bed_bath_table': 'bed_bath_table',
    'health_beauty': 'health_beauty',
    'sports_leisure': 'sports_leisure',
    'furniture_decor': 'furniture_decor',
    'computers_accessories': 'computers_accessories',
    'housewares': 'housewares',
    'watches_gifts': 'watches_gifts',
    'telephony': 'telephony',
    'auto': 'auto',
    'toys': 'toys',
    'cool_stuff': 'cool_stuff',
    'perfumery': 'perfumery',
    'baby': 'baby',
    'stationery': 'stationery',
    'pet_shop': 'pet_shop',
    'garden_tools': 'garden_tools',
    'home_appliances': 'home_appliances',
    'books': 'books',
    'cds_dvds': 'cds_dvds',
    'fashion': 'fashion',
}
translation_df = pd.DataFrame({
    'product_category_name': list(translations.keys()),
    'product_category_name_english': list(translations.values()),
})

# Save all files
raw_dir = Path("data/raw")
raw_dir.mkdir(parents=True, exist_ok=True)

orders_df.to_csv(raw_dir / "olist_orders_dataset.csv", index=False)
customers_df.to_csv(raw_dir / "olist_customers_dataset.csv", index=False)
sellers_df.to_csv(raw_dir / "olist_sellers_dataset.csv", index=False)
products_df.to_csv(raw_dir / "olist_products_dataset.csv", index=False)
order_items_df.to_csv(raw_dir / "olist_order_items_dataset.csv", index=False)
payments_df.to_csv(raw_dir / "olist_order_payments_dataset.csv", index=False)
reviews_df.to_csv(raw_dir / "olist_order_reviews_dataset.csv", index=False)
geolocation_df.to_csv(raw_dir / "olist_geolocation_dataset.csv", index=False)
translation_df.to_csv(raw_dir / "product_category_name_translation.csv", index=False)

print("Test data generated successfully!")
print(f"Orders: {len(orders_df)}")
print(f"Customers: {len(customers_df)}")
print(f"Sellers: {len(sellers_df)}")
print(f"Products: {len(products_df)}")
print(f"Order Items: {len(order_items_df)}")
print(f"Payments: {len(payments_df)}")
print(f"Reviews: {len(reviews_df)}")
print(f"Geolocation: {len(geolocation_df)}")
print(f"Translations: {len(translation_df)}")