"""Feature Store for Previsão Atraso de Entrega.

PostgreSQL-based feature store with tables for train/test features
and serving-time lookups for seller/customer historical metrics.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
from datetime import datetime

import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from psycopg2.pool import SimpleConnectionPool

from previsao_atraso.config import settings


class FeatureStore:
    """PostgreSQL feature store for train/test features and serving lookups."""

    def __init__(self, connection_url: str = None, pool_size: int = 5):
        """Initialize feature store connection pool.

        Args:
            connection_url: PostgreSQL connection URL. Defaults to settings.feature_store_url
            pool_size: Connection pool size
        """
        self.connection_url = connection_url or settings.feature_store_url
        self.pool = SimpleConnectionPool(1, pool_size, self.connection_url)
        self._init_tables()

    def _init_tables(self):
        """Create feature store tables if they don't exist."""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Features train table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS features_train (
                        order_id VARCHAR(255) PRIMARY KEY,
                        customer_id VARCHAR(255) NOT NULL,
                        seller_id VARCHAR(255) NOT NULL,
                        product_id VARCHAR(255) NOT NULL,
                        order_purchase_timestamp TIMESTAMP NOT NULL,
                        order_status VARCHAR(50),
                        -- Target
                        delayed INTEGER NOT NULL,
                        delay_days FLOAT NOT NULL,
                        -- Customer features
                        customer_state VARCHAR(10),
                        customer_city VARCHAR(100),
                        customer_order_count INTEGER DEFAULT 0,
                        customer_avg_ticket FLOAT DEFAULT 0.0,
                        -- Seller features (historical)
                        seller_total_orders INTEGER DEFAULT 0,
                        seller_avg_delivery_days FLOAT DEFAULT 0.0,
                        seller_delay_rate FLOAT DEFAULT 0.0,
                        seller_cancellation_rate FLOAT DEFAULT 0.0,
                        -- Product features
                        product_category VARCHAR(100),
                        product_weight_g FLOAT,
                        product_length_cm FLOAT,
                        product_height_cm FLOAT,
                        product_width_cm FLOAT,
                        product_price_percentile FLOAT DEFAULT 0.5,
                        -- Order features
                        total_price FLOAT,
                        total_freight FLOAT,
                        item_count INTEGER DEFAULT 1,
                        payment_type VARCHAR(50),
                        payment_installments INTEGER DEFAULT 1,
                        -- Metadata
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                # Features test table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS features_test (
                        order_id VARCHAR(255) PRIMARY KEY,
                        customer_id VARCHAR(255) NOT NULL,
                        seller_id VARCHAR(255) NOT NULL,
                        product_id VARCHAR(255) NOT NULL,
                        order_purchase_timestamp TIMESTAMP NOT NULL,
                        order_status VARCHAR(50),
                        -- Target
                        delayed INTEGER NOT NULL,
                        delay_days FLOAT NOT NULL,
                        -- Customer features
                        customer_state VARCHAR(10),
                        customer_city VARCHAR(100),
                        customer_order_count INTEGER DEFAULT 0,
                        customer_avg_ticket FLOAT DEFAULT 0.0,
                        -- Seller features (historical)
                        seller_total_orders INTEGER DEFAULT 0,
                        seller_avg_delivery_days FLOAT DEFAULT 0.0,
                        seller_delay_rate FLOAT DEFAULT 0.0,
                        seller_cancellation_rate FLOAT DEFAULT 0.0,
                        -- Product features
                        product_category VARCHAR(100),
                        product_weight_g FLOAT,
                        product_length_cm FLOAT,
                        product_height_cm FLOAT,
                        product_width_cm FLOAT,
                        product_price_percentile FLOAT DEFAULT 0.5,
                        -- Order features
                        total_price FLOAT,
                        total_freight FLOAT,
                        item_count INTEGER DEFAULT 1,
                        payment_type VARCHAR(50),
                        payment_installments INTEGER DEFAULT 1,
                        -- Metadata
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                # Serving lookup tables for historical metrics
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS seller_historical_metrics (
                        seller_id VARCHAR(255) PRIMARY KEY,
                        total_orders INTEGER DEFAULT 0,
                        avg_delivery_days FLOAT DEFAULT 0.0,
                        delay_rate FLOAT DEFAULT 0.0,
                        cancellation_rate FLOAT DEFAULT 0.0,
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                cur.execute("""
                    CREATE TABLE IF NOT EXISTS customer_historical_metrics (
                        customer_id VARCHAR(255) PRIMARY KEY,
                        state VARCHAR(10),
                        city VARCHAR(100),
                        order_count INTEGER DEFAULT 0,
                        avg_ticket FLOAT DEFAULT 0.0,
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                # Product reference table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS product_features (
                        product_id VARCHAR(255) PRIMARY KEY,
                        category VARCHAR(100),
                        weight_g FLOAT,
                        length_cm FLOAT,
                        height_cm FLOAT,
                        width_cm FLOAT,
                        price_percentile FLOAT DEFAULT 0.5,
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                # Indexes for performance
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_features_train_purchase_ts
                    ON features_train(order_purchase_timestamp);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_features_test_purchase_ts
                    ON features_test(order_purchase_timestamp);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_features_train_customer
                    ON features_train(customer_id);
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_features_train_seller
                    ON features_train(seller_id);
                """)

                conn.commit()
                print("Feature store tables initialized/verified")

    @contextmanager
    def get_connection(self):
        """Get a connection from the pool."""
        conn = self.pool.getconn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            self.pool.putconn(conn)

    def write_features(
        self,
        df: pd.DataFrame,
        table: str = "features_train",
        batch_size: int = 1000
    ) -> int:
        """Write features DataFrame to PostgreSQL.

        Args:
            df: Features DataFrame
            table: Target table ('features_train' or 'features_test')
            batch_size: Batch size for bulk insert

        Returns:
            Number of rows written
        """
        if table not in ("features_train", "features_test"):
            raise ValueError(f"Invalid table: {table}")

        # Ensure required columns exist
        required_cols = [
            "order_id", "customer_id", "seller_id", "product_id",
            "order_purchase_timestamp", "delayed", "delay_days"
        ]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column missing: {col}")

        # Prepare columns for insert (exclude created_at)
        insert_cols = [c for c in df.columns if c != "created_at"]

        # Convert DataFrame to list of tuples
        data = df[insert_cols].values.tolist()

        placeholders = ", ".join(["%s"] * len(insert_cols))
        columns_str = ", ".join(insert_cols)

        insert_sql = f"""
            INSERT INTO {table} ({columns_str})
            VALUES ({placeholders})
            ON CONFLICT (order_id) DO UPDATE SET
                {", ".join([f"{c} = EXCLUDED.{c}" for c in insert_cols if c != "order_id"])},
                created_at = CURRENT_TIMESTAMP
        """

        rows_written = 0
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                for i in range(0, len(data), batch_size):
                    batch = data[i:i + batch_size]
                    execute_values(cur, insert_sql, batch)
                    rows_written += len(batch)

        print(f"Wrote {rows_written} rows to {table}")
        return rows_written

    def read_features(
        self,
        table: str = "features_train",
        limit: Optional[int] = None,
        where: Optional[str] = None
    ) -> pd.DataFrame:
        """Read features from PostgreSQL.

        Args:
            table: Source table ('features_train' or 'features_test')
            limit: Optional row limit
            where: Optional WHERE clause

        Returns:
            Features DataFrame
        """
        if table not in ("features_train", "features_test"):
            raise ValueError(f"Invalid table: {table}")

        sql = f"SELECT * FROM {table}"
        if where:
            sql += f" WHERE {where}"
        sql += " ORDER BY order_purchase_timestamp"
        if limit:
            sql += f" LIMIT {limit}"

        with self.get_connection() as conn:
            df = pd.read_sql(sql, conn)

        # Parse timestamps
        if "order_purchase_timestamp" in df.columns:
            df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])

        return df

    def get_seller_metrics(self, seller_ids: List[str]) -> pd.DataFrame:
        """Get historical seller metrics for serving.

        Args:
            seller_ids: List of seller IDs to look up

        Returns:
            DataFrame with seller metrics
        """
        if not seller_ids:
            return pd.DataFrame(columns=[
                "seller_id", "total_orders", "avg_delivery_days",
                "delay_rate", "cancellation_rate"
            ])

        placeholders = ", ".join(["%s"] * len(seller_ids))
        sql = f"""
            SELECT seller_id, total_orders, avg_delivery_days,
                   delay_rate, cancellation_rate
            FROM seller_historical_metrics
            WHERE seller_id IN ({placeholders})
        """

        with self.get_connection() as conn:
            df = pd.read_sql(sql, conn, params=tuple(seller_ids))

        return df

    def get_customer_metrics(self, customer_ids: List[str]) -> pd.DataFrame:
        """Get historical customer metrics for serving.

        Args:
            customer_ids: List of customer IDs to look up

        Returns:
            DataFrame with customer metrics
        """
        if not customer_ids:
            return pd.DataFrame(columns=[
                "customer_id", "state", "city", "order_count", "avg_ticket"
            ])

        placeholders = ", ".join(["%s"] * len(customer_ids))
        sql = f"""
            SELECT customer_id, state, city, order_count, avg_ticket
            FROM customer_historical_metrics
            WHERE customer_id IN ({placeholders})
        """

        with self.get_connection() as conn:
            df = pd.read_sql(sql, conn, params=tuple(customer_ids))

        return df

    def get_product_features(self, product_ids: List[str]) -> pd.DataFrame:
        """Get product features for serving.

        Args:
            product_ids: List of product IDs to look up

        Returns:
            DataFrame with product features
        """
        if not product_ids:
            return pd.DataFrame(columns=[
                "product_id", "category", "weight_g", "length_cm",
                "height_cm", "width_cm", "price_percentile"
            ])

        placeholders = ", ".join(["%s"] * len(product_ids))
        sql = f"""
            SELECT product_id, category, weight_g, length_cm,
                   height_cm, width_cm, price_percentile
            FROM product_features
            WHERE product_id IN ({placeholders})
        """

        with self.get_connection() as conn:
            df = pd.read_sql(sql, conn, params=tuple(product_ids))

        return df

    def upsert_seller_metrics(self, metrics_df: pd.DataFrame) -> int:
        """Upsert seller historical metrics.

        Args:
            metrics_df: DataFrame with seller metrics

        Returns:
            Number of rows upserted
        """
        required_cols = ["seller_id", "total_orders", "avg_delivery_days",
                         "delay_rate", "cancellation_rate"]
        for col in required_cols:
            if col not in metrics_df.columns:
                raise ValueError(f"Required column missing: {col}")

        data = metrics_df[required_cols].values.tolist()
        placeholders = ", ".join(["%s"] * len(required_cols))

        insert_sql = f"""
            INSERT INTO seller_historical_metrics ({", ".join(required_cols)}, last_updated)
            VALUES ({placeholders}, CURRENT_TIMESTAMP)
            ON CONFLICT (seller_id) DO UPDATE SET
                total_orders = EXCLUDED.total_orders,
                avg_delivery_days = EXCLUDED.avg_delivery_days,
                delay_rate = EXCLUDED.delay_rate,
                cancellation_rate = EXCLUDED.cancellation_rate,
                last_updated = CURRENT_TIMESTAMP
        """

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(cur, insert_sql, data)

        return len(data)

    def upsert_customer_metrics(self, metrics_df: pd.DataFrame) -> int:
        """Upsert customer historical metrics."""
        required_cols = ["customer_id", "state", "city", "order_count", "avg_ticket"]
        for col in required_cols:
            if col not in metrics_df.columns:
                raise ValueError(f"Required column missing: {col}")

        data = metrics_df[required_cols].values.tolist()
        placeholders = ", ".join(["%s"] * len(required_cols))

        insert_sql = f"""
            INSERT INTO customer_historical_metrics ({", ".join(required_cols)}, last_updated)
            VALUES ({placeholders}, CURRENT_TIMESTAMP)
            ON CONFLICT (customer_id) DO UPDATE SET
                state = EXCLUDED.state,
                city = EXCLUDED.city,
                order_count = EXCLUDED.order_count,
                avg_ticket = EXCLUDED.avg_ticket,
                last_updated = CURRENT_TIMESTAMP
        """

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(cur, insert_sql, data)

        return len(data)

    def upsert_product_features(self, features_df: pd.DataFrame) -> int:
        """Upsert product features."""
        required_cols = ["product_id", "category", "weight_g", "length_cm",
                         "height_cm", "width_cm", "price_percentile"]
        for col in required_cols:
            if col not in features_df.columns:
                raise ValueError(f"Required column missing: {col}")

        data = features_df[required_cols].values.tolist()
        placeholders = ", ".join(["%s"] * len(required_cols))

        insert_sql = f"""
            INSERT INTO product_features ({", ".join(required_cols)}, last_updated)
            VALUES ({placeholders}, CURRENT_TIMESTAMP)
            ON CONFLICT (product_id) DO UPDATE SET
                category = EXCLUDED.category,
                weight_g = EXCLUDED.weight_g,
                length_cm = EXCLUDED.length_cm,
                height_cm = EXCLUDED.height_cm,
                width_cm = EXCLUDED.width_cm,
                price_percentile = EXCLUDED.price_percentile,
                last_updated = CURRENT_TIMESTAMP
        """

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(cur, insert_sql, data)

        return len(data)

    def populate_serving_tables(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame = None
    ) -> Dict[str, int]:
        """Populate serving lookup tables from train (and optionally test) features.

        Args:
            train_df: Training features
            test_df: Optional test features (for more recent history)

        Returns:
            Dict with counts of upserted rows per table
        """
        # Seller metrics - aggregate from train
        seller_cols = ["seller_id", "seller_total_orders", "seller_avg_delivery_days",
                       "seller_delay_rate", "seller_cancellation_rate"]
        seller_df = train_df[seller_cols].drop_duplicates(subset=["seller_id"]).copy()
        seller_df.columns = ["seller_id", "total_orders", "avg_delivery_days",
                             "delay_rate", "cancellation_rate"]

        # Customer metrics
        customer_cols = ["customer_id", "customer_state", "customer_city",
                         "customer_order_count", "customer_avg_ticket"]
        customer_df = train_df[customer_cols].drop_duplicates(subset=["customer_id"]).copy()
        customer_df.columns = ["customer_id", "state", "city", "order_count", "avg_ticket"]

        # Product features
        product_cols = ["product_id", "product_category", "product_weight_g",
                        "product_length_cm", "product_height_cm", "product_width_cm",
                        "product_price_percentile"]
        product_df = train_df[product_cols].drop_duplicates(subset=["product_id"]).copy()
        product_df.columns = ["product_id", "category", "weight_g", "length_cm",
                              "height_cm", "width_cm", "price_percentile"]

        counts = {}
        counts["seller_metrics"] = self.upsert_seller_metrics(seller_df)
        counts["customer_metrics"] = self.upsert_customer_metrics(customer_df)
        counts["product_features"] = self.upsert_product_features(product_df)

        print(f"Populated serving tables: {counts}")
        return counts

    def get_stats(self) -> Dict[str, Any]:
        """Get feature store statistics."""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT COUNT(*) as count FROM features_train")
                train_count = cur.fetchone()["count"]

                cur.execute("SELECT COUNT(*) as count FROM features_test")
                test_count = cur.fetchone()["count"]

                cur.execute("SELECT COUNT(*) as count FROM seller_historical_metrics")
                seller_count = cur.fetchone()["count"]

                cur.execute("SELECT COUNT(*) as count FROM customer_historical_metrics")
                customer_count = cur.fetchone()["count"]

                cur.execute("SELECT COUNT(*) as count FROM product_features")
                product_count = cur.fetchone()["count"]

        return {
            "train_rows": train_count,
            "test_rows": test_count,
            "seller_metrics": seller_count,
            "customer_metrics": customer_count,
            "product_features": product_count,
        }

    def close(self):
        """Close connection pool."""
        self.pool.closeall()


# Convenience functions
def get_feature_store() -> FeatureStore:
    """Get a FeatureStore instance with default settings."""
    return FeatureStore()


def write_features_to_store(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Dict[str, int]:
    """Write train and test features to feature store.

    Args:
        train_df: Training features
        test_df: Test features

    Returns:
        Dict with row counts
    """
    store = get_feature_store()
    try:
        train_count = store.write_features(train_df, "features_train")
        test_count = store.write_features(test_df, "features_test")
        store.populate_serving_tables(train_df, test_df)
        return {"train": train_count, "test": test_count}
    finally:
        store.close()


if __name__ == "__main__":
    # Test connection and write sample data
    from previsao_atraso.features.engineering import run_feature_engineering

    train_df, test_df = run_feature_engineering()
    store = get_feature_store()

    try:
        # Write features
        store.write_features(train_df, "features_train")
        store.write_features(test_df, "features_test")

        # Populate serving tables
        store.populate_serving_tables(train_df, test_df)

        # Print stats
        stats = store.get_stats()
        print(f"Feature store stats: {stats}")

        # Test lookups
        sample_sellers = train_df["seller_id"].unique()[:5]
        seller_metrics = store.get_seller_metrics(sample_sellers.tolist())
        print(f"Sample seller metrics:\n{seller_metrics}")

    finally:
        store.close()