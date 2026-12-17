"""Download Olist Brazilian E-commerce dataset from Kaggle."""
import os
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import kaggle

# Add src to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from previsao_atraso.config import settings


EXPECTED_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
]

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"


def setup_kaggle_credentials() -> bool:
    """Set up Kaggle credentials from environment variables."""
    username = os.getenv("KAGGLE_USERNAME") or settings.kaggle_username
    key = os.getenv("KAGGLE_KEY") or settings.kaggle_key

    if not username or not key:
        print("Kaggle credentials not found in environment.")
        print("Set KAGGLE_USERNAME and KAGGLE_KEY environment variables.")
        print("Get them from: https://www.kaggle.com/settings/account")
        return False

    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key
    return True


def download_from_kaggle(raw_dir: Path) -> bool:
    """Download dataset from Kaggle."""
    print(f"Downloading {KAGGLE_DATASET} from Kaggle...")
    try:
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET,
            path=str(raw_dir),
            unzip=True,
        )
        print("Download complete.")
        return True
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        return False


def download_from_mirror(raw_dir: Path) -> bool:
    """Download dataset from a mirror (fallback)."""
    # Mirror URL - using a known public mirror
    mirror_url = "https://storage.googleapis.com/kaggle-datasets/olistbr/brazilian-ecommerce.zip"
    zip_path = raw_dir / "brazilian-ecommerce.zip"

    print(f"Downloading from mirror: {mirror_url}")
    try:
        urlretrieve(mirror_url, zip_path)
        print("Download complete. Extracting...")

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(raw_dir)

        zip_path.unlink()  # Remove zip after extraction
        print("Extraction complete.")
        return True
    except Exception as e:
        print(f"Mirror download failed: {e}")
        if zip_path.exists():
            zip_path.unlink()
        return False


def verify_files(raw_dir: Path) -> bool:
    """Verify all expected files exist and are non-empty."""
    print("Verifying downloaded files...")
    all_ok = True

    for filename in EXPECTED_FILES:
        file_path = raw_dir / filename
        if not file_path.exists():
            print(f"  MISSING: {filename}")
            all_ok = False
        elif file_path.stat().st_size == 0:
            print(f"  EMPTY: {filename}")
            all_ok = False
        else:
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"  OK: {filename} ({size_mb:.1f} MB)")

    return all_ok


def main():
    """Main download function."""
    raw_dir = settings.project_root / settings.data_raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Target directory: {raw_dir}")
    print(f"Expected files: {len(EXPECTED_FILES)}")

    # Try Kaggle first
    if setup_kaggle_credentials():
        success = download_from_kaggle(raw_dir)
    else:
        print("Skipping Kaggle (no credentials). Trying mirror...")
        success = False

    # Fallback to mirror
    if not success:
        success = download_from_mirror(raw_dir)

    if not success:
        print("\nAll download methods failed.")
        print("Manual download option:")
        print(f"1. Go to: https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
        print("2. Download the dataset ZIP")
        print(f"3. Extract all 8 CSV files to: {raw_dir}")
        sys.exit(1)

    # Verify
    if verify_files(raw_dir):
        print("\n✓ All files downloaded and verified successfully!")
        sys.exit(0)
    else:
        print("\n✗ Some files are missing or empty.")
        sys.exit(1)


if __name__ == "__main__":
    main()