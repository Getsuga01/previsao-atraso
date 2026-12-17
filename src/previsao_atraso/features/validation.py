"""Data validation for feature engineering pipeline.

This module validates:
1. Temporal split integrity (no data leakage)
2. Feature availability at purchase time
3. Schema compliance
4. Data quality checks
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from datetime import datetime

from previsao_atraso.config import settings

TEMPORAL_SPLIT_DATE = pd.Timestamp(settings.temporal_split_date)
DELAY_THRESHOLD_DAYS = settings.model_threshold_days

# Expected feature columns for schema validation
EXPECTED_FEATURE_COLUMNS = {
    # Identifiers
    "order_id", "customer_id", "seller_id", "product_id",
    # Temporal
    "order_purchase_timestamp", "order_approved_at",
    "order_delivered_customer_date", "order_estimated_delivery_date",
    # Target
    "delayed", "delay_days",
    # Customer features
    "customer_state", "customer_city",
    "customer_order_count", "customer_avg_ticket",
    # Seller features (historical only)
    "seller_total_orders", "seller_avg_delivery_days",
    "seller_delay_rate", "seller_cancellation_rate",
    # Product features
    "product_category", "product_weight_g",
    "product_length_cm", "product_height_cm", "product_width_cm",
    "product_price_percentile",
    # Order features
    "total_price", "total_freight", "item_count",
    "payment_type", "payment_installments",
    # Status
    "order_status",
}


def validate_temporal_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    timestamp_col: str = "order_purchase_timestamp"
) -> Dict[str, Any]:
    """Validate that temporal split is correct with no leakage.

    Args:
        train_df: Training features DataFrame
        test_df: Test features DataFrame
        timestamp_col: Column name for purchase timestamp

    Returns:
        Dictionary with validation results
    """
    results = {
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    # Check train dates
    train_dates = pd.to_datetime(train_df[timestamp_col])
    test_dates = pd.to_datetime(test_df[timestamp_col])

    train_max = train_dates.max()
    test_min = test_dates.min()

    results["stats"]["train_max_date"] = str(train_max)
    results["stats"]["test_min_date"] = str(test_min)
    results["stats"]["split_date"] = str(TEMPORAL_SPLIT_DATE)

    # Train must be strictly before split date
    if train_max >= TEMPORAL_SPLIT_DATE:
        results["passed"] = False
        results["errors"].append(
            f"TRAIN LEAKAGE: Max train date {train_max} >= split date {TEMPORAL_SPLIT_DATE}"
        )

    # Test must be on or after split date
    if test_min < TEMPORAL_SPLIT_DATE:
        results["passed"] = False
        results["errors"].append(
            f"TEST LEAKAGE: Min test date {test_min} < split date {TEMPORAL_SPLIT_DATE}"
        )

    # No overlap
    if train_max >= test_min:
        results["passed"] = False
        results["errors"].append(
            f"OVERLAP: Train max {train_max} >= Test min {test_min}"
        )

    # Stats
    results["stats"]["train_rows"] = len(train_df)
    results["stats"]["test_rows"] = len(test_df)
    results["stats"]["train_date_range"] = f"{train_dates.min()} to {train_max}"
    results["stats"]["test_date_range"] = f"{test_min} to {test_dates.max()}"

    return results


def validate_no_target_leakage(
    df: pd.DataFrame,
    feature_cols: List[str] = None
) -> Dict[str, Any]:
    """Validate that no features are derived from target variables.

    Args:
        df: Features DataFrame
        feature_cols: List of feature column names to check

    Returns:
        Dictionary with validation results
    """
    results = {
        "passed": True,
        "errors": [],
        "warnings": [],
        "suspected_leakage": []
    }

    target_cols = ["delayed", "delay_days", "delay_days_raw"]

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in target_cols]

    # Check for suspicious column names that might indicate leakage
    suspicious_patterns = [
        "delay", "late", "overdue", "past_due", "actual_delivery",
        "delivered_customer", "delivery_days"
    ]

    for col in feature_cols:
        col_lower = col.lower()
        for pattern in suspicious_patterns:
            if pattern in col_lower and col not in target_cols:
                results["suspected_leakage"].append(col)
                results["warnings"].append(
                    f"SUSPICIOUS COLUMN: '{col}' contains '{pattern}' - verify not target-derived"
                )

    # Check correlation with target (if target present)
    if "delayed" in df.columns:
        for col in feature_cols:
            if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                try:
                    corr = df[col].corr(df["delayed"])
                    if abs(corr) > 0.95:  # Near-perfect correlation suggests leakage
                        results["errors"].append(
                            f"HIGH CORRELATION LEAKAGE: '{col}' has {corr:.4f} correlation with target"
                        )
                        results["passed"] = False
                except Exception:
                    pass  # Skip if correlation fails

    return results


def validate_feature_availability_at_purchase(
    df: pd.DataFrame
) -> Dict[str, Any]:
    """Validate that all features are available at purchase time.

    Args:
        df: Features DataFrame

    Returns:
        Dictionary with validation results
    """
    results = {
        "passed": True,
        "errors": [],
        "warnings": [],
        "future_features": []
    }

    # Features that should NOT be available at purchase time
    future_indicators = [
        "delivered", "review", "answer", "carrier", "shipping_limit",
        "payment_value", "payment_sequential"
    ]

    for col in df.columns:
        col_lower = col.lower()
        for indicator in future_indicators:
            if indicator in col_lower:
                # Allow some known columns that are available at purchase
                allowed = [
                    "order_estimated_delivery_date",  # Known at purchase
                    "shipping_limit_date",  # Known at purchase (seller commitment)
                    "payment_type", "payment_installments"  # Known at purchase
                ]
                if col not in allowed:
                    results["future_features"].append(col)
                    results["warnings"].append(
                        f"POTENTIAL FUTURE FEATURE: '{col}' contains '{indicator}'"
                    )

    return results


def validate_schema(
    df: pd.DataFrame,
    expected_columns: set = None
) -> Dict[str, Any]:
    """Validate DataFrame schema matches expected columns.

    Args:
        df: DataFrame to validate
        expected_columns: Set of expected column names

    Returns:
        Dictionary with validation results
    """
    if expected_columns is None:
        expected_columns = EXPECTED_FEATURE_COLUMNS

    results = {
        "passed": True,
        "errors": [],
        "warnings": [],
        "missing_columns": [],
        "extra_columns": [],
    }

    actual_columns = set(df.columns)
    missing = expected_columns - actual_columns
    extra = actual_columns - expected_columns

    if missing:
        results["missing_columns"] = list(missing)
        results["warnings"].append(f"Missing expected columns: {missing}")

    if extra:
        results["extra_columns"] = list(extra)
        results["warnings"].append(f"Extra columns not in schema: {extra}")

    # Check for critical columns
    critical_columns = ["order_id", "delayed", "delay_days", "order_purchase_timestamp"]
    for col in critical_columns:
        if col not in actual_columns:
            results["errors"].append(f"CRITICAL COLUMN MISSING: '{col}'")
            results["passed"] = False

    return results


def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate data quality: nulls, duplicates, value ranges.

    Args:
        df: DataFrame to validate

    Returns:
        Dictionary with validation results
    """
    results = {
        "passed": True,
        "errors": [],
        "warnings": [],
        "null_counts": {},
        "duplicate_rows": 0,
    }

    # Null checks on critical columns
    critical_cols = ["order_id", "customer_id", "seller_id", "product_id",
                     "order_purchase_timestamp", "delayed", "delay_days"]

    for col in critical_cols:
        if col in df.columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                results["null_counts"][col] = int(null_count)
                results["warnings"].append(f"NULLS in critical column '{col}': {null_count}")

    # Duplicate order_ids
    if "order_id" in df.columns:
        dup_count = df["order_id"].duplicated().sum()
        results["duplicate_rows"] = int(dup_count)
        if dup_count > 0:
            results["warnings"].append(f"DUPLICATE order_ids: {dup_count}")

    # Value range checks
    if "delayed" in df.columns:
        invalid = ~df["delayed"].isin([0, 1])
        if invalid.any():
            results["errors"].append(f"INVALID 'delayed' values: {df.loc[invalid, 'delayed'].unique()}")
            results["passed"] = False

    if "delay_days" in df.columns:
        negative = df["delay_days"] < 0
        if negative.any():
            results["errors"].append(f"NEGATIVE 'delay_days': {negative.sum()} rows")
            results["passed"] = False

    if "seller_delay_rate" in df.columns:
        out_of_range = (df["seller_delay_rate"] < 0) | (df["seller_delay_rate"] > 1)
        if out_of_range.any():
            results["warnings"].append(f"seller_delay_rate out of [0,1]: {out_of_range.sum()} rows")

    if "customer_order_count" in df.columns:
        negative = df["customer_order_count"] < 0
        if negative.any():
            results["warnings"].append(f"NEGATIVE customer_order_count: {negative.sum()} rows")

    return results


def validate_seller_metrics_temporal(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    order_items_df: pd.DataFrame
) -> Dict[str, Any]:
    """Validate that seller metrics use only pre-purchase history.

    This is a critical check - seller metrics at time of purchase
    must not include the current order or any future orders.

    Args:
        train_df: Training features
        test_df: Test features
        orders_df: Raw orders DataFrame
        order_items_df: Raw order items DataFrame

    Returns:
        Dictionary with validation results
    """
    results = {
        "passed": True,
        "errors": [],
        "warnings": [],
        "checks": {}
    }

    # For a sample of test orders, verify seller metrics don't include that order
    test_sample = test_df.sample(min(100, len(test_df)), random_state=42)

    leakage_count = 0
    for _, row in test_sample.iterrows():
        order_id = row["order_id"]
        seller_id = row["seller_id"]
        purchase_ts = pd.Timestamp(row["order_purchase_timestamp"])

        # Get all orders for this seller before this purchase
        seller_orders = order_items_df[order_items_df["seller_id"] == seller_id]["order_id"].unique()
        seller_order_history = orders_df[
            (orders_df["order_id"].isin(seller_orders)) &
            (orders_df["order_purchase_timestamp"] < purchase_ts)
        ]

        # The seller_total_orders in features should match this count
        expected_count = len(seller_order_history)
        actual_count = row.get("seller_total_orders", -1)

        if actual_count != expected_count:
            leakage_count += 1
            if leakage_count <= 5:  # Report first few
                results["warnings"].append(
                    f"SELLER METRICS MISMATCH: order={order_id}, seller={seller_id}, "
                    f"expected={expected_count}, actual={actual_count}"
                )

    results["checks"]["sample_checked"] = len(test_sample)
    results["checks"]["mismatches"] = leakage_count

    if leakage_count > 0:
        results["passed"] = False
        results["errors"].append(
            f"SELLER METRICS LEAKAGE: {leakage_count}/{len(test_sample)} sampled orders "
            f"have seller metrics that don't match pre-purchase history"
        )

    return results


def run_all_validations(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    orders_df: pd.DataFrame = None,
    order_items_df: pd.DataFrame = None
) -> Dict[str, Any]:
    """Run all validation checks on train and test features.

    Args:
        train_df: Training features
        test_df: Test features
        orders_df: Raw orders (for seller metrics validation)
        order_items_df: Raw order items (for seller metrics validation)

    Returns:
        Aggregated validation results
    """
    all_results = {
        "passed": True,
        "checks": {}
    }

    # 1. Temporal split validation
    print("Validating temporal split...")
    temporal_results = validate_temporal_split(train_df, test_df)
    all_results["checks"]["temporal_split"] = temporal_results
    if not temporal_results["passed"]:
        all_results["passed"] = False

    # 2. Target leakage validation
    print("Validating no target leakage...")
    for name, df in [("train", train_df), ("test", test_df)]:
        leakage_results = validate_no_target_leakage(df)
        all_results["checks"][f"no_target_leakage_{name}"] = leakage_results
        if not leakage_results["passed"]:
            all_results["passed"] = False

    # 3. Feature availability at purchase
    print("Validating feature availability at purchase...")
    for name, df in [("train", train_df), ("test", test_df)]:
        avail_results = validate_feature_availability_at_purchase(df)
        all_results["checks"][f"feature_availability_{name}"] = avail_results

    # 4. Schema validation
    print("Validating schema...")
    for name, df in [("train", train_df), ("test", test_df)]:
        schema_results = validate_schema(df)
        all_results["checks"][f"schema_{name}"] = schema_results
        if not schema_results["passed"]:
            all_results["passed"] = False

    # 5. Data quality
    print("Validating data quality...")
    for name, df in [("train", train_df), ("test", test_df)]:
        quality_results = validate_data_quality(df)
        all_results["checks"][f"data_quality_{name}"] = quality_results
        if not quality_results["passed"]:
            all_results["passed"] = False

    # 6. Seller metrics temporal validation (if raw data provided)
    if orders_df is not None and order_items_df is not None:
        print("Validating seller metrics temporal integrity...")
        seller_results = validate_seller_metrics_temporal(
            train_df, test_df, orders_df, order_items_df
        )
        all_results["checks"]["seller_metrics_temporal"] = seller_results
        if not seller_results["passed"]:
            all_results["passed"] = False

    return all_results


def print_validation_report(results: Dict[str, Any]) -> None:
    """Print a formatted validation report."""
    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)
    print(f"Overall: {'✅ PASSED' if results['passed'] else '❌ FAILED'}")
    print()

    for check_name, check_results in results.get("checks", {}).items():
        status = "✅" if check_results.get("passed", True) else "❌"
        print(f"{status} {check_name}")

        for error in check_results.get("errors", []):
            print(f"  ERROR: {error}")

        for warning in check_results.get("warnings", []):
            print(f"  WARN:  {warning}")

        if "stats" in check_results:
            for key, value in check_results["stats"].items():
                print(f"  INFO:  {key} = {value}")

    print("=" * 60)


if __name__ == "__main__":
    # Quick test with synthetic data
    from previsao_atraso.features.engineering import run_feature_engineering

    train_df, test_df = run_feature_engineering()

    # Load raw data for seller metrics validation
    from previsao_atraso.features.engineering import load_raw_data
    from previsao_atraso.config import settings

    raw_data = load_raw_data(settings.project_root / settings.data_raw_dir)
    orders_df = raw_data["orders"]
    order_items_df = raw_data["order_items"]

    results = run_all_validations(train_df, test_df, orders_df, order_items_df)
    print_validation_report(results)

    if not results["passed"]:
        exit(1)