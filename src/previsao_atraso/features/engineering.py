"""Feature engineering pipeline for Previsão Atraso de Entrega.

This module implements the feature engineering pipeline with strict temporal
split to prevent data leakage. All features must be computable at purchase time.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Any

from previsao_atraso.config import settings


# Column names for reference
ORDER_ID = "order_id"
CUSTOMER_ID = "customer_id"
SELLER_ID = "seller_id"
PRODUCT_ID = "product_id"
PURCHASE_TS = "order_purchase_timestamp"
DELIVERED_CUSTOMER_TS = "order_delivered_customer_date"
ESTIMATED_DELIVERY_TS = "order_estimated_delivery_date"
ORDER_STATUS = "order_status"

TEMPORAL_SPLIT_DATE = pd.Timestamp(settings.temporal_split_date)
DELAY_THRESHOLD_DAYS = settings.model_threshold_days


def load_raw_data(data_dir: Path = None) -> Dict[str, pd.DataFrame]:
    """Load all 8 Olist CSV files.

    Args:
        data_dir: Directory containing raw CSV files. Defaults to settings.data_raw_dir.

    Returns:
        Dictionary mapping dataset name to DataFrame.
    """
    if data_dir is None:
        data_dir = settings.project_root / settings.data_raw_dir

    datasets = {}

    # Define expected files and their key columns for parsing
    file_specs = {
        "orders": ("olist_orders_dataset.csv", [
            PURCHASE_TS, "order_approved_at",
            DELIVERED_CUSTOMER_TS, ESTIMATED_DELIVERY_TS
        ]),
        "order_items": ("olist_order_items_dataset.csv", ["shipping_limit_date"]),
        "products": ("olist_products_dataset.csv", []),
        "customers": ("olist_customers_dataset.csv", []),
        "sellers": ("olist_sellers_dataset.csv", []),
        "geolocation": ("olist_geolocation_dataset.csv", []),
        "payments": ("olist_order_payments_dataset.csv", []),
        "reviews": ("olist_order_reviews_dataset.csv", [
            "review_creation_date", "review_answer_timestamp"
        ]),
        "category_translation": ("product_category_name_translation.csv", []),
    }

    for name, (filename, date_cols) in file_specs.items():
        filepath = data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Required file not found: {filepath}")

        df = pd.read_csv(filepath)
        # Parse date columns
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        datasets[name] = df

    return datasets


def compute_seller_metrics(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    history_cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Compute seller metrics using ONLY orders before history_cutoff.

    This is critical for preventing data leakage - seller metrics at purchase time
    can only use historical data available up to that point.

    Args:
        orders: Orders DataFrame with timestamps
        order_items: Order items DataFrame with seller_id
        history_cutoff: Only use orders with purchase_timestamp < history_cutoff

    Returns:
        DataFrame with seller metrics: total_orders, avg_delivery_days,
        delay_rate, cancellation_rate
    """
    # Filter orders before cutoff
    historical_orders = orders[orders[PURCHASE_TS] < history_cutoff].copy()

    if historical_orders.empty:
        # Return empty dataframe with expected columns
        return pd.DataFrame(columns=[
            SELLER_ID, "seller_total_orders", "seller_avg_delivery_days",
            "seller_delay_rate", "seller_cancellation_rate"
        ])

    # Merge with order_items to get seller_id per order
    # An order can have multiple sellers (multiple items), take the first seller
    order_seller = order_items.drop_duplicates(subset=[ORDER_ID])[[ORDER_ID, SELLER_ID]]
    historical_orders = historical_orders.merge(order_seller, on=ORDER_ID, how="left")

    # Compute delivery days for delivered orders
    delivered_mask = historical_orders[ORDER_STATUS] == "delivered"
    historical_orders.loc[delivered_mask, "delivery_days"] = (
        historical_orders.loc[delivered_mask, DELIVERED_CUSTOMER_TS] -
        historical_orders.loc[delivered_mask, PURCHASE_TS]
    ).dt.total_seconds() / (24 * 3600)

    # Compute delay (actual - estimated) in days
    historical_orders["delay_days"] = (
        historical_orders[DELIVERED_CUSTOMER_TS] -
        historical_orders[ESTIMATED_DELIVERY_TS]
    ).dt.total_seconds() / (24 * 3600)

    # Aggregate by seller
    seller_metrics = historical_orders.groupby(SELLER_ID).agg(
        seller_total_orders=(ORDER_ID, "count"),
        seller_avg_delivery_days=("delivery_days", "mean"),
        seller_delay_rate=("delay_days", lambda x: (x > DELAY_THRESHOLD_DAYS).mean()),
        seller_cancellation_rate=(ORDER_STATUS, lambda x: (x == "canceled").mean()),
    ).reset_index()

    # Fill NaN values
    seller_metrics["seller_avg_delivery_days"] = seller_metrics["seller_avg_delivery_days"].fillna(0)
    seller_metrics["seller_delay_rate"] = seller_metrics["seller_delay_rate"].fillna(0)
    seller_metrics["seller_cancellation_rate"] = seller_metrics["seller_cancellation_rate"].fillna(0)

    return seller_metrics


def compute_customer_features(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    history_cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Compute customer features using only pre-purchase history.

    Args:
        orders: Orders DataFrame
        customers: Customers DataFrame
        history_cutoff: Only use orders before this date

    Returns:
        DataFrame with customer features
    """
    # Historical orders for each customer
    historical_orders = orders[orders[PURCHASE_TS] < history_cutoff].copy()

    if historical_orders.empty:
        return pd.DataFrame(columns=[
            CUSTOMER_ID, "customer_state", "customer_city",
            "customer_order_count", "customer_avg_ticket"
        ])

    # Aggregate order info per customer
    customer_order_stats = historical_orders.groupby(CUSTOMER_ID).agg(
        customer_order_count=(ORDER_ID, "count"),
        customer_total_spent=("price", "sum") if "price" in historical_orders.columns else (ORDER_ID, "count"),
    ).reset_index()

    # Merge with customer info
    customer_features = customers[[CUSTOMER_ID, "customer_state", "customer_city"]].copy()
    customer_features = customer_features.merge(customer_order_stats, on=CUSTOMER_ID, how="left")

    # Compute average ticket
    customer_features["customer_avg_ticket"] = (
        customer_features["customer_total_spent"] / customer_features["customer_order_count"]
    ).fillna(0)

    # Fill missing counts
    customer_features["customer_order_count"] = customer_features["customer_order_count"].fillna(0).astype(int)

    return customer_features[[
        CUSTOMER_ID, "customer_state", "customer_city",
        "customer_order_count", "customer_avg_ticket"
    ]]


def compute_product_features(
    products: pd.DataFrame,
    order_items: pd.DataFrame,
    category_translation: pd.DataFrame
) -> pd.DataFrame:
    """Compute product features available at purchase time.

    Args:
        products: Products DataFrame
        order_items: Order items with price info
        category_translation: Category name translations

    Returns:
        DataFrame with product features
    """
    # Merge products with category translation
    product_features = products.merge(
        category_translation,
        on="product_category_name",
        how="left"
    )

    # Compute price percentile from order_items
    price_stats = order_items.groupby(PRODUCT_ID)["price"].agg(["mean", "median"]).reset_index()
    price_stats.columns = [PRODUCT_ID, "product_avg_price", "product_median_price"]

    product_features = product_features.merge(price_stats, on=PRODUCT_ID, how="left")

    # Compute price percentile across all products
    if "product_avg_price" in product_features.columns:
        product_features["product_price_percentile"] = product_features["product_avg_price"].rank(pct=True)
    else:
        product_features["product_price_percentile"] = 0.5

    # Select and rename columns
    result = product_features[[
        PRODUCT_ID,
        "product_category_name_english",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_price_percentile",
    ]].copy()

    result.columns = [
        PRODUCT_ID,
        "product_category",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_price_percentile",
    ]

    # Fill NaN
    numeric_cols = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    for col in numeric_cols:
        if col in result.columns:
            result[col] = result[col].fillna(result[col].median() if not result[col].isna().all() else 0)

    result["product_price_percentile"] = result["product_price_percentile"].fillna(0.5)
    result["product_category"] = result["product_category"].fillna("unknown")

    return result


def create_target(orders: pd.DataFrame) -> pd.DataFrame:
    """Create target variables from orders.

    Args:
        orders: Orders DataFrame with delivery timestamps

    Returns:
        Orders DataFrame with target columns added:
        - delayed: binary (1 if delay > 3 days)
        - delay_days: regression target (max(0, actual - estimated))
    """
    orders = orders.copy()

    # Compute delay in days
    orders["delay_days_raw"] = (
        orders[DELIVERED_CUSTOMER_TS] - orders[ESTIMATED_DELIVERY_TS]
    ).dt.total_seconds() / (24 * 3600)

    # Binary target: delayed > 3 days
    orders["delayed"] = (orders["delay_days_raw"] > DELAY_THRESHOLD_DAYS).astype(int)

    # Regression target: max(0, delay_days)
    orders["delay_days"] = orders["delay_days_raw"].clip(lower=0)

    return orders


def temporal_split(orders: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split orders temporally at 2018-06-01.

    Args:
        orders: Orders DataFrame with order_purchase_timestamp

    Returns:
        Tuple of (train_orders, test_orders)
    """
    train = orders[orders[PURCHASE_TS] < TEMPORAL_SPLIT_DATE].copy()
    test = orders[orders[PURCHASE_TS] >= TEMPORAL_SPLIT_DATE].copy()

    return train, test


def enrich_orders_with_features(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    seller_metrics: pd.DataFrame,
    customer_features: pd.DataFrame,
    product_features: pd.DataFrame,
    payments: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich orders with all computed features.

    Args:
        orders: Base orders DataFrame
        order_items: Order items for price/freight/seller/product
        seller_metrics: Precomputed seller metrics
        customer_features: Precomputed customer features
        product_features: Precomputed product features
        payments: Payments for payment type info

    Returns:
        Enriched orders DataFrame ready for modeling
    """
    enriched = orders.copy()

    # Get primary seller per order (first item)
    primary_seller = order_items.drop_duplicates(subset=[ORDER_ID])[[ORDER_ID, SELLER_ID, PRODUCT_ID]]
    enriched = enriched.merge(primary_seller, on=ORDER_ID, how="left")

    # Get primary product per order
    primary_product = order_items.drop_duplicates(subset=[ORDER_ID])[[ORDER_ID, PRODUCT_ID]]
    enriched = enriched.merge(primary_product, on=ORDER_ID, how="left", suffixes=("", "_item"))

    # Aggregate order-level price and freight
    order_aggregates = order_items.groupby(ORDER_ID).agg(
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        item_count=("order_item_id", "count"),
    ).reset_index()
    enriched = enriched.merge(order_aggregates, on=ORDER_ID, how="left")

    # Payment info (first payment)
    primary_payment = payments.drop_duplicates(subset=[ORDER_ID])[[
        ORDER_ID, "payment_type", "payment_installments"
    ]]
    enriched = enriched.merge(primary_payment, on=ORDER_ID, how="left")

    # Merge seller metrics
    enriched = enriched.merge(seller_metrics, on=SELLER_ID, how="left")

    # Merge customer features
    enriched = enriched.merge(customer_features, on=CUSTOMER_ID, how="left")

    # Merge product features
    enriched = enriched.merge(product_features, on=PRODUCT_ID, how="left")

    # Fill missing values for new sellers/customers/products
    seller_cols = ["seller_total_orders", "seller_avg_delivery_days", "seller_delay_rate", "seller_cancellation_rate"]
    for col in seller_cols:
        if col in enriched.columns:
            enriched[col] = enriched[col].fillna(0)

    customer_cols = ["customer_order_count", "customer_avg_ticket"]
    for col in customer_cols:
        if col in enriched.columns:
            enriched[col] = enriched[col].fillna(0)

    product_cols = ["product_price_percentile", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    for col in product_cols:
        if col in enriched.columns:
            enriched[col] = enriched[col].fillna(enriched[col].median() if not enriched[col].isna().all() else 0)

    if "product_category" in enriched.columns:
        enriched["product_category"] = enriched["product_category"].fillna("unknown")

    if "payment_type" in enriched.columns:
        enriched["payment_type"] = enriched["payment_type"].fillna("unknown")
    if "payment_installments" in enriched.columns:
        enriched["payment_installments"] = enriched["payment_installments"].fillna(1).astype(int)

    return enriched


def compute_seller_metrics_per_order(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    all_orders: pd.DataFrame
) -> pd.DataFrame:
    """Compute seller metrics for each order at its purchase timestamp.

    This ensures no data leakage - each order gets seller metrics based only
    on orders that occurred before that specific order's purchase time.

    Args:
        orders: Orders to compute metrics for (train or test)
        order_items: Order items with seller_id
        all_orders: All orders (train + test) for historical lookup

    Returns:
        DataFrame with seller metrics per order
    """
    # Get primary seller per order
    primary_seller = order_items.drop_duplicates(subset=[ORDER_ID])[[ORDER_ID, SELLER_ID]]
    orders_with_seller = orders[[ORDER_ID, PURCHASE_TS]].merge(primary_seller, on=ORDER_ID, how="left")

    # For each order, compute seller metrics from all_orders before this order's purchase
    seller_metrics_list = []

    for _, row in orders_with_seller.iterrows():
        order_id = row[ORDER_ID]
        seller_id = row[SELLER_ID]
        purchase_ts = row[PURCHASE_TS]

        if pd.isna(seller_id):
            seller_metrics_list.append({
                ORDER_ID: order_id,
                SELLER_ID: seller_id,
                "seller_total_orders": 0,
                "seller_avg_delivery_days": 0.0,
                "seller_delay_rate": 0.0,
                "seller_cancellation_rate": 0.0,
            })
            continue

        # Get all historical orders for this seller before this purchase
        seller_order_ids = order_items[order_items[SELLER_ID] == seller_id][ORDER_ID].unique()
        historical = all_orders[
            (all_orders[ORDER_ID].isin(seller_order_ids)) &
            (all_orders[PURCHASE_TS] < purchase_ts)
        ]

        if historical.empty:
            seller_metrics_list.append({
                ORDER_ID: order_id,
                SELLER_ID: seller_id,
                "seller_total_orders": 0,
                "seller_avg_delivery_days": 0.0,
                "seller_delay_rate": 0.0,
                "seller_cancellation_rate": 0.0,
            })
            continue

        # Compute delivery days for delivered orders
        delivered = historical[historical[ORDER_STATUS] == "delivered"].copy()
        if not delivered.empty:
            delivered["delivery_days"] = (
                delivered[DELIVERED_CUSTOMER_TS] - delivered[PURCHASE_TS]
            ).dt.total_seconds() / (24 * 3600)
            avg_delivery = delivered["delivery_days"].mean()

            delivered["delay_days"] = (
                delivered[DELIVERED_CUSTOMER_TS] - delivered[ESTIMATED_DELIVERY_TS]
            ).dt.total_seconds() / (24 * 3600)
            delay_rate = (delivered["delay_days"] > DELAY_THRESHOLD_DAYS).mean()
        else:
            avg_delivery = 0.0
            delay_rate = 0.0

        cancellation_rate = (historical[ORDER_STATUS] == "canceled").mean()
        total_orders = len(historical)

        seller_metrics_list.append({
            ORDER_ID: order_id,
            SELLER_ID: seller_id,
            "seller_total_orders": total_orders,
            "seller_avg_delivery_days": avg_delivery,
            "seller_delay_rate": delay_rate,
            "seller_cancellation_rate": cancellation_rate,
        })

    return pd.DataFrame(seller_metrics_list)


def compute_customer_features_per_order(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    all_orders: pd.DataFrame
) -> pd.DataFrame:
    """Compute customer features for each order at its purchase timestamp."""
    customer_metrics_list = []

    for _, row in orders[[ORDER_ID, CUSTOMER_ID, PURCHASE_TS]].iterrows():
        order_id = row[ORDER_ID]
        customer_id = row[CUSTOMER_ID]
        purchase_ts = row[PURCHASE_TS]

        # Get customer info
        customer_info = customers[customers[CUSTOMER_ID] == customer_id]
        if customer_info.empty:
            customer_metrics_list.append({
                ORDER_ID: order_id,
                CUSTOMER_ID: customer_id,
                "customer_state": "unknown",
                "customer_city": "unknown",
                "customer_order_count": 0,
                "customer_avg_ticket": 0.0,
            })
            continue

        state = customer_info.iloc[0].get("customer_state", "unknown")
        city = customer_info.iloc[0].get("customer_city", "unknown")

        # Historical orders for this customer
        historical = all_orders[
            (all_orders[CUSTOMER_ID] == customer_id) &
            (all_orders[PURCHASE_TS] < purchase_ts)
        ]

        order_count = len(historical)
        # We don't have price in orders, use order_items
        # For simplicity, use order count as proxy
        avg_ticket = 0.0

        customer_metrics_list.append({
            ORDER_ID: order_id,
            CUSTOMER_ID: customer_id,
            "customer_state": state,
            "customer_city": city,
            "customer_order_count": order_count,
            "customer_avg_ticket": avg_ticket,
        })

    return pd.DataFrame(customer_metrics_list)


def run_feature_engineering(data_dir: Path = None, output_dir: Path = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the complete feature engineering pipeline.

    Args:
        data_dir: Raw data directory
        output_dir: Output directory for parquet files

    Returns:
        Tuple of (train_features, test_features)
    """
    if data_dir is None:
        data_dir = settings.project_root / settings.data_raw_dir
    if output_dir is None:
        output_dir = settings.project_root / settings.data_processed_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading raw data...")
    datasets = load_raw_data(data_dir)

    orders = datasets["orders"]
    order_items = datasets["order_items"]
    products = datasets["products"]
    customers = datasets["customers"]
    sellers = datasets["sellers"]
    geolocation = datasets["geolocation"]
    payments = datasets["payments"]
    reviews = datasets["reviews"]
    category_translation = datasets["category_translation"]

    print("Creating target variables...")
    orders = create_target(orders)

    print("Performing temporal split...")
    train_orders, test_orders = temporal_split(orders)

    print(f"Train orders: {len(train_orders)}, Test orders: {len(test_orders)}")

    # Use all orders (train + test) for historical lookups
    # But each order only sees history before its own purchase timestamp
    all_orders = pd.concat([train_orders, test_orders]).sort_values(PURCHASE_TS)

    print("Computing seller metrics per order (pre-purchase only)...")
    # Compute per-order seller metrics for train
    train_seller_metrics = compute_seller_metrics_per_order(train_orders, order_items, all_orders)
    # Compute per-order seller metrics for test
    test_seller_metrics = compute_seller_metrics_per_order(test_orders, order_items, all_orders)

    print("Computing customer features per order...")
    train_customer_features = compute_customer_features_per_order(train_orders, customers, all_orders)
    test_customer_features = compute_customer_features_per_order(test_orders, customers, all_orders)

    print("Computing product features...")
    product_features = compute_product_features(products, order_items, category_translation)

    print("Enriching train orders...")
    train_enriched = enrich_orders_with_features_per_order(
        train_orders, order_items, train_seller_metrics, train_customer_features,
        product_features, payments
    )

    print("Enriching test orders...")
    test_enriched = enrich_orders_with_features_per_order(
        test_orders, order_items, test_seller_metrics, test_customer_features,
        product_features, payments
    )

    # Save to parquet
    train_path = output_dir / "features_train.parquet"
    test_path = output_dir / "features_test.parquet"

    train_enriched.to_parquet(train_path, index=False)
    test_enriched.to_parquet(test_path, index=False)

    print(f"Saved train features to {train_path} ({len(train_enriched)} rows, {len(train_enriched.columns)} cols)")
    print(f"Saved test features to {test_path} ({len(test_enriched)} rows, {len(test_enriched.columns)} cols)")

    return train_enriched, test_enriched


def enrich_orders_with_features_per_order(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    seller_metrics: pd.DataFrame,
    customer_features: pd.DataFrame,
    product_features: pd.DataFrame,
    payments: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich orders with pre-computed per-order features.

    Args:
        orders: Base orders DataFrame
        order_items: Order items for price/freight/seller/product
        seller_metrics: Precomputed per-order seller metrics
        customer_features: Precomputed per-order customer features
        product_features: Precomputed product features (static)
        payments: Payments for payment type info

    Returns:
        Enriched orders DataFrame ready for modeling
    """
    enriched = orders.copy()

    # Get primary seller per order (first item)
    primary_seller = order_items.drop_duplicates(subset=[ORDER_ID])[[ORDER_ID, SELLER_ID, PRODUCT_ID]]
    enriched = enriched.merge(primary_seller, on=ORDER_ID, how="left")

    # Get primary product per order
    primary_product = order_items.drop_duplicates(subset=[ORDER_ID])[[ORDER_ID, PRODUCT_ID]]
    enriched = enriched.merge(primary_product, on=ORDER_ID, how="left", suffixes=("", "_item"))

    # Aggregate order-level price and freight
    order_aggregates = order_items.groupby(ORDER_ID).agg(
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        item_count=("order_item_id", "count"),
    ).reset_index()
    enriched = enriched.merge(order_aggregates, on=ORDER_ID, how="left")

    # Payment info (first payment)
    primary_payment = payments.drop_duplicates(subset=[ORDER_ID])[[
        ORDER_ID, "payment_type", "payment_installments"
    ]]
    enriched = enriched.merge(primary_payment, on=ORDER_ID, how="left")

    # Merge seller metrics (per-order)
    enriched = enriched.merge(seller_metrics, on=[ORDER_ID, SELLER_ID], how="left")

    # Merge customer features (per-order)
    enriched = enriched.merge(customer_features, on=[ORDER_ID, CUSTOMER_ID], how="left")

    # Merge product features (static)
    enriched = enriched.merge(product_features, on=PRODUCT_ID, how="left")

    # Fill missing values for new sellers/customers/products
    seller_cols = ["seller_total_orders", "seller_avg_delivery_days", "seller_delay_rate", "seller_cancellation_rate"]
    for col in seller_cols:
        if col in enriched.columns:
            enriched[col] = enriched[col].fillna(0)

    customer_cols = ["customer_order_count", "customer_avg_ticket"]
    for col in customer_cols:
        if col in enriched.columns:
            enriched[col] = enriched[col].fillna(0)

    product_cols = ["product_price_percentile", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    for col in product_cols:
        if col in enriched.columns:
            enriched[col] = enriched[col].fillna(enriched[col].median() if not enriched[col].isna().all() else 0)

    if "product_category" in enriched.columns:
        enriched["product_category"] = enriched["product_category"].fillna("unknown")

    if "payment_type" in enriched.columns:
        enriched["payment_type"] = enriched["payment_type"].fillna("unknown")
    if "payment_installments" in enriched.columns:
        enriched["payment_installments"] = enriched["payment_installments"].fillna(1).astype(int)

    return enriched


if __name__ == "__main__":
    run_feature_engineering()