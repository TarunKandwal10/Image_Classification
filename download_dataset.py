"""
Helper script to download the Cats vs Dogs dataset.
Run this before running Assignment-9.py

This script will download and extract the dataset into the 'dataset' folder.
"""
import os
import sys
import zipfile
import urllib.request

def download_dataset():
    dataset_dir = "dataset"
    
    # Check if dataset already exists
    if os.path.exists(dataset_dir) and os.listdir(dataset_dir):
        print("Dataset folder already exists and is not empty.")
        print("Skipping download.")
        return
    
    print("=" * 50)
    print("  Cats vs Dogs Dataset Downloader")
    print("=" * 50)
    print()
    print("This script requires you to download the dataset manually from Kaggle.")
    print()
    print("Steps:")
    print("1. Go to: https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset")
    print("2. Click 'Download' button")
    print("3. Save the zip file in this project folder")
    print("4. Run this script again")
    print()
    
    # Look for any zip file in current directory
    zip_files = [f for f in os.listdir('.') if f.endswith('.zip')]
    
    if not zip_files:
        print("No zip file found in current directory.")
        print("Please download the dataset from Kaggle and place the zip file here.")
        sys.exit(1)
    
    # Try to find the dataset zip
    dataset_zip = None
    for zf in zip_files:
        if 'dog' in zf.lower() or 'cat' in zf.lower() or 'classification' in zf.lower() or 'archive' in zf.lower():
            dataset_zip = zf
            break
    
    if dataset_zip is None:
        print(f"Found zip files: {zip_files}")
        dataset_zip = zip_files[0]
        print(f"Using: {dataset_zip}")
    
    print(f"\nExtracting {dataset_zip}...")
    
    # Create dataset directory
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Extract
    with zipfile.ZipFile(dataset_zip, 'r') as zip_ref:
        zip_ref.extractall(dataset_dir)
    
    print(f"Dataset extracted to '{dataset_dir}/' folder.")
    print("\nFolder structure:")
    for root, dirs, files in os.walk(dataset_dir):
        level = root.replace(dataset_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        if files:
            sub_indent = ' ' * 2 * (level + 1)
            print(f'{sub_indent}{len(files)} files')
    
    print("\nDone! You can now run Assignment-9.py")

if __name__ == "__main__":
    download_dataset()
