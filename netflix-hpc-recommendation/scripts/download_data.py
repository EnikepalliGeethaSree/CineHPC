import os
import sys
import requests
import zipfile
import io
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

def download_movielens_dataset():
    logger.info("=" * 80)
    logger.info("DOWNLOADING MOVIELENS DATASET")
    logger.info("=" * 80)
    
    os.makedirs(DATA_DIR, exist_ok=True)
    
    movies_file = os.path.join(DATA_DIR, "movies.csv")
    ratings_file = os.path.join(DATA_DIR, "ratings.csv")
    
    if os.path.exists(movies_file) and os.path.exists(ratings_file):
        logger.info("Dataset already exists. Skipping download.")
        return True
    
    try:
        logger.info(f"Downloading from: {MOVIELENS_URL}")
        logger.info("This may take a few minutes...")
        
        response = requests.get(MOVIELENS_URL, stream=True, timeout=60)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        logger.info(f"Download size: {total_size / (1024*1024):.2f} MB")
        
        zip_content = io.BytesIO()
        downloaded = 0
        
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                zip_content.write(chunk)
                downloaded += len(chunk)
                progress = (downloaded / total_size) * 100 if total_size > 0 else 0
                print(f"\rProgress: {progress:.1f}%", end='', flush=True)
        
        print()
        logger.info("Download complete. Extracting files...")
        
        with zipfile.ZipFile(zip_content) as zip_ref:
            for file_info in zip_ref.infolist():
                if file_info.filename.endswith('.csv'):
                    filename = os.path.basename(file_info.filename)
                    target_path = os.path.join(DATA_DIR, filename)
                    
                    with zip_ref.open(file_info) as source, open(target_path, 'wb') as target:
                        target.write(source.read())
                    
                    logger.info(f"Extracted: {filename}")
        
        logger.info("=" * 80)
        logger.info("DATASET DOWNLOAD COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Files saved to: {DATA_DIR}")
        logger.info(f"  - movies.csv")
        logger.info(f"  - ratings.csv")
        logger.info(f"  - tags.csv (if available)")
        logger.info("=" * 80)
        
        return True
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Error downloading dataset: {e}")
        logger.error("Download failed. Get the file manually from %s and unzip the CSVs into %s", MOVIELENS_URL, DATA_DIR)
        return False
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return False

def verify_dataset():
    logger.info("\nVerifying dataset...")
    
    movies_file = os.path.join(DATA_DIR, "movies.csv")
    ratings_file = os.path.join(DATA_DIR, "ratings.csv")
    
    if not os.path.exists(movies_file):
        logger.warning(f"movies.csv not found at {movies_file}")
        return False
    
    if not os.path.exists(ratings_file):
        logger.warning(f"ratings.csv not found at {ratings_file}")
        return False
    
    import pandas as pd
    
    try:
        movies = pd.read_csv(movies_file)
        ratings = pd.read_csv(ratings_file)
        
        logger.info("Dataset verification successful!")
        logger.info(f"Movies: {len(movies)} entries")
        logger.info(f"Ratings: {len(ratings)} entries")
        logger.info(f"Users: {ratings['userId'].nunique()}")
        
        return True
    except Exception as e:
        logger.error(f"Error reading dataset: {e}")
        return False

def main():
    success = download_movielens_dataset()
    
    if success:
        verify_dataset()
        logger.info("\nNext steps:")
        logger.info("1. Run preprocessing: python preprocessing/data_preprocessor.py")
        logger.info("2. Train:             mpiexec -n 4 python hpc_training/train.py")
    else:
        sys.exit(1)

if __name__ == '__main__':
    main()