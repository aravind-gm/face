"""
Quick Start Guide and Setup Script
"""

import os
import sys
from pathlib import Path

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def check_environment():
    """Check if required packages are installed"""
    print_section("CHECKING ENVIRONMENT")
    
    required_packages = [
        'numpy', 'pandas', 'opencv-cv2', 'PIL', 'sklearn',
        'tensorflow', 'matplotlib', 'seaborn', 'tqdm'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        package_import = package.replace('-', '_').replace('opencv_cv2', 'cv2').replace('PIL', 'PIL')
        try:
            __import__(package_import)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is NOT installed")
            missing_packages.append(package)
    
    if missing_packages:
        print("\n⚠ Missing packages detected!")
        print("Please install them using:")
        print(f"  pip install {' '.join(missing_packages)}")
        return False
    else:
        print("\n✓ All required packages are installed!")
        return True

def check_directories():
    """Check if project directories exist"""
    print_section("CHECKING PROJECT STRUCTURE")
    
    required_dirs = [
        'data/raw',
        'data/processed',
        'data/combined',
        'models/saved_models',
        'models/logs',
        'src',
        'notebooks'
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} - MISSING")
            all_exist = False
    
    return all_exist

def count_datasets():
    """Count available datasets"""
    print_section("CHECKING DATASETS")
    
    raw_data_dir = Path('data/raw')
    
    if not raw_data_dir.exists():
        print("⚠ data/raw directory not found!")
        return 0
    
    # Count subdirectories
    subdirs = [d for d in raw_data_dir.iterdir() if d.is_dir()]
    csv_files = list(raw_data_dir.glob('*.csv'))
    
    print(f"Found {len(subdirs)} dataset directories")
    print(f"Found {len(csv_files)} CSV files")
    
    if len(subdirs) == 0 and len(csv_files) == 0:
        print("\n⚠ No datasets found in data/raw/")
        print("Please place your datasets in the data/raw/ directory")
        print("\nSupported formats:")
        print("  1. Folders with structure: data/raw/dataset_name/emotion/image.jpg")
        print("  2. CSV files with columns: image_path, emotion")
        return 0
    
    return len(subdirs) + len(csv_files)

def print_next_steps(has_data):
    """Print next steps for the user"""
    print_section("NEXT STEPS")
    
    if not has_data:
        print("\n1. ADD YOUR DATASETS")
        print("   Place your facial expression datasets in: data/raw/")
        print("   Supported formats:")
        print("     • Folders organized by emotion: data/raw/dataset1/happy/img001.jpg")
        print("     • CSV files with image paths and labels")
        print()
    
    print("2. INSTALL DEPENDENCIES (if not done)")
    print("   pip install -r requirements.txt")
    print()
    
    if has_data:
        print("3. PREPROCESS YOUR DATA")
        print("   python src/data_preprocessing.py --input_dir data/raw --output_dir data/combined")
        print()
        
        print("4. TRAIN THE MODEL")
        print("   python src/train.py --data_dir data/combined --epochs 50 --batch_size 32")
        print()
        
        print("5. EVALUATE THE MODEL")
        print("   python src/evaluate.py --model_path models/saved_models/best_model_*.h5")
        print()
        
        print("6. MAKE PREDICTIONS")
        print("   python src/predict.py --model_path models/saved_models/best_model_*.h5 --image_path path/to/image.jpg")
    
    print("\nFor more details, see README.md")

def main():
    print()
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "FACIAL EXPRESSION RECOGNITION" + " "*24 + "║")
    print("║" + " "*21 + "Quick Start Setup" + " "*28 + "║")
    print("╚" + "="*68 + "╝")
    
    # Check environment
    env_ok = check_environment()
    
    # Check directories
    dirs_ok = check_directories()
    
    # Check datasets
    dataset_count = count_datasets()
    
    # Print next steps
    print_next_steps(dataset_count > 0)
    
    # Final summary
    print_section("SETUP SUMMARY")
    status_env = "✓" if env_ok else "✗"
    status_dirs = "✓" if dirs_ok else "✗"
    status_data = "✓" if dataset_count > 0 else "⚠"
    
    print(f"{status_env} Python Environment")
    print(f"{status_dirs} Project Structure")
    print(f"{status_data} Datasets ({dataset_count} found)")
    
    if env_ok and dirs_ok and dataset_count > 0:
        print("\n🎉 You're ready to start training!")
    elif not env_ok:
        print("\n⚠ Please install required packages first")
    elif dataset_count == 0:
        print("\n⚠ Please add your datasets to data/raw/")
    
    print()

if __name__ == '__main__':
    main()
