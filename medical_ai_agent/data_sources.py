"""
Medical Data Sources Configuration

This module contains URLs and configurations for downloading medical guidelines,
treatment protocols, and pharmaceutical datasets for the AIIMS RAG system.

Usage:
    python data_sources.py --download-all
    python data_sources.py --download aiims_guidelines
    python data_sources.py --download pharmaceutical_data
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class DataSourceType(Enum):
    """Types of medical data sources."""
    PDF_GUIDELINE = "pdf_guideline"
    WEB_PROTOCOL = "web_protocol"
    KAGGLE_DATASET = "kaggle_dataset"
    CSV_DATABASE = "csv_database"


@dataclass
class MedicalDataSource:
    """Configuration for a medical data source."""
    name: str
    url: str
    source_type: DataSourceType
    description: str
    priority: int  # 1 = highest priority
    requires_auth: bool = False
    output_dir: Optional[str] = None
    
    def get_local_path(self, base_dir: str = "data") -> Path:
        """Get the local path where this data should be saved."""
        if self.output_dir:
            return Path(base_dir) / self.output_dir
        return Path(base_dir) / self.name


# Medical Guidelines and Treatment Protocols
MEDICAL_GUIDELINES: Dict[str, MedicalDataSource] = {
    "aiims_rishikesh_stg": MedicalDataSource(
        name="aiims_rishikesh_standard_treatment_guidelines",
        url="https://aiimsrishikesh.edu.in/documents/standard-treatment-guidelines.pdf",
        source_type=DataSourceType.PDF_GUIDELINE,
        description="AIIMS Rishikesh Standard Treatment Guidelines - Comprehensive medical protocols",
        priority=1,
        requires_auth=False,
        output_dir="guidelines"
    ),
    
    "icmr_stw": MedicalDataSource(
        name="icmr_standard_treatment_workflows",
        url="https://www.icmr.gov.in/standard-treatment-workflows-stws",
        source_type=DataSourceType.WEB_PROTOCOL,
        description="ICMR Standard Treatment Workflows (STWs) - National treatment protocols",
        priority=1,
        requires_auth=False,
        output_dir="guidelines"
    ),
}

# Pharmaceutical Datasets
PHARMACEUTICAL_DATASETS: Dict[str, MedicalDataSource] = {
    "1mg_medicines": MedicalDataSource(
        name="1mg_medicines_dataset",
        url="https://www.kaggle.com/datasets/mukuldeshantri/1mg-medicines-order-online-dataset",
        source_type=DataSourceType.KAGGLE_DATASET,
        description="1mg Medicine Database - Over 18,000+ Indian medicines with composition, manufacturer, price",
        priority=2,
        requires_auth=True,  # Requires Kaggle API
        output_dir="pharmaceutical"
    ),
    
    "indian_pharma": MedicalDataSource(
        name="indian_pharmaceutical_products",
        url="https://www.kaggle.com/datasets/rishgeeky/indian-pharmaceutical-products",
        source_type=DataSourceType.KAGGLE_DATASET,
        description="Indian Pharmaceutical Products - Comprehensive drug information database",
        priority=2,
        requires_auth=True,  # Requires Kaggle API
        output_dir="pharmaceutical"
    ),
}

# All data sources combined
ALL_SOURCES = {**MEDICAL_GUIDELINES, **PHARMACEUTICAL_DATASETS}


# Additional AIIMS Guidelines (Add your local PDFs here)
LOCAL_GUIDELINE_PATHS = [
    # Example: "path/to/aiims_hypoglycemia_protocol.pdf",
    # Example: "path/to/aiims_diabetes_management.pdf",
]


class DataDownloader:
    """Handles downloading medical data sources."""
    
    def __init__(self, base_dir: str = "data"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
    
    def download_pdf(self, source: MedicalDataSource) -> Optional[Path]:
        """Download a PDF guideline."""
        try:
            import requests
            from tqdm import tqdm
            
            local_path = source.get_local_path(str(self.base_dir))
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            output_file = local_path / f"{source.name}.pdf"
            
            if output_file.exists():
                print(f"✓ {source.name} already downloaded")
                return output_file
            
            print(f"Downloading {source.name}...")
            response = requests.get(source.url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_file, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            print(f"✓ Downloaded: {output_file}")
            return output_file
            
        except Exception as e:
            print(f"✗ Failed to download {source.name}: {e}")
            return None
    
    def download_web_protocol(self, source: MedicalDataSource) -> Optional[Path]:
        """
        Download web-based treatment protocols.
        Note: ICMR STWs may require manual download or web scraping.
        """
        print(f"⚠ {source.name} requires manual download from: {source.url}")
        print(f"  Please visit the URL and download PDFs to: {source.get_local_path(str(self.base_dir))}")
        return None
    
    def download_kaggle_dataset(self, source: MedicalDataSource) -> Optional[Path]:
        """
        Download Kaggle dataset using Kaggle API.
        Requires: pip install kaggle && kaggle API token setup
        """
        try:
            import kaggle
            
            local_path = source.get_local_path(str(self.base_dir))
            local_path.mkdir(parents=True, exist_ok=True)
            
            # Extract dataset ID from URL
            # Example: https://www.kaggle.com/datasets/mukuldeshantri/1mg-medicines-order-online-dataset
            dataset_id = "/".join(source.url.split("/")[-2:])
            
            print(f"Downloading {source.name} from Kaggle...")
            kaggle.api.dataset_download_files(
                dataset_id,
                path=str(local_path),
                unzip=True
            )
            
            print(f"✓ Downloaded: {local_path}")
            return local_path
            
        except ImportError:
            print("✗ Kaggle API not installed. Install with: pip install kaggle")
            print("  Setup instructions: https://www.kaggle.com/docs/api")
            return None
        except Exception as e:
            print(f"✗ Failed to download {source.name}: {e}")
            print(f"  Manual download: {source.url}")
            return None
    
    def download_source(self, source: MedicalDataSource) -> Optional[Path]:
        """Download a data source based on its type."""
        if source.source_type == DataSourceType.PDF_GUIDELINE:
            return self.download_pdf(source)
        elif source.source_type == DataSourceType.WEB_PROTOCOL:
            return self.download_web_protocol(source)
        elif source.source_type == DataSourceType.KAGGLE_DATASET:
            return self.download_kaggle_dataset(source)
        else:
            print(f"✗ Unsupported source type: {source.source_type}")
            return None
    
    def download_all_guidelines(self) -> List[Path]:
        """Download all medical guidelines (priority 1)."""
        downloaded = []
        for key, source in MEDICAL_GUIDELINES.items():
            if source.priority == 1:
                path = self.download_source(source)
                if path:
                    downloaded.append(path)
        return downloaded
    
    def download_all_datasets(self) -> List[Path]:
        """Download all pharmaceutical datasets (priority 2)."""
        downloaded = []
        for key, source in PHARMACEUTICAL_DATASETS.items():
            path = self.download_source(source)
            if path:
                downloaded.append(path)
        return downloaded
    
    def download_all(self) -> List[Path]:
        """Download all available data sources."""
        downloaded = []
        
        # Sort by priority
        sorted_sources = sorted(ALL_SOURCES.values(), key=lambda x: x.priority)
        
        for source in sorted_sources:
            path = self.download_source(source)
            if path:
                downloaded.append(path)
        
        return downloaded


def print_data_sources_summary():
    """Print a summary of all configured data sources."""
    print("\n" + "="*80)
    print("MEDICAL AI AGENT - DATA SOURCES CONFIGURATION")
    print("="*80 + "\n")
    
    print("📚 MEDICAL GUIDELINES (Priority 1 - Core Treatment Protocols)")
    print("-" * 80)
    for key, source in MEDICAL_GUIDELINES.items():
        auth_marker = "🔒" if source.requires_auth else "🌐"
        print(f"{auth_marker} {source.name}")
        print(f"   {source.description}")
        print(f"   URL: {source.url}")
        print(f"   Type: {source.source_type.value}")
        print()
    
    print("\n💊 PHARMACEUTICAL DATASETS (Priority 2 - Drug Information)")
    print("-" * 80)
    for key, source in PHARMACEUTICAL_DATASETS.items():
        auth_marker = "🔒" if source.requires_auth else "🌐"
        print(f"{auth_marker} {source.name}")
        print(f"   {source.description}")
        print(f"   URL: {source.url}")
        print(f"   Type: {source.source_type.value}")
        print()
    
    print("="*80)
    print(f"Total Sources: {len(ALL_SOURCES)}")
    print("="*80 + "\n")


def main():
    """Main entry point for data source management."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Download medical data sources for AIIMS RAG system"
    )
    parser.add_argument(
        "--download",
        choices=["all", "guidelines", "datasets"] + list(ALL_SOURCES.keys()),
        help="Download specific data sources"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all configured data sources"
    )
    parser.add_argument(
        "--base-dir",
        default="data",
        help="Base directory for downloaded data (default: data/)"
    )
    
    args = parser.parse_args()
    
    if args.list or not args.download:
        print_data_sources_summary()
        return
    
    downloader = DataDownloader(base_dir=args.base_dir)
    
    if args.download == "all":
        print("\n🚀 Downloading all data sources...\n")
        downloaded = downloader.download_all()
    elif args.download == "guidelines":
        print("\n📚 Downloading medical guidelines...\n")
        downloaded = downloader.download_all_guidelines()
    elif args.download == "datasets":
        print("\n💊 Downloading pharmaceutical datasets...\n")
        downloaded = downloader.download_all_datasets()
    elif args.download in ALL_SOURCES:
        print(f"\n⬇️  Downloading {args.download}...\n")
        source = ALL_SOURCES[args.download]
        path = downloader.download_source(source)
        downloaded = [path] if path else []
    else:
        print(f"✗ Unknown source: {args.download}")
        return
    
    print(f"\n✅ Downloaded {len(downloaded)} data source(s)")
    
    if downloaded:
        print("\n📤 Next steps:")
        print("   1. Upload PDFs to RAG system:")
        print("      python upload_rag.py --batch data/guidelines/")
        print("   2. Process pharmaceutical datasets:")
        print("      python process_pharma_data.py data/pharmaceutical/")


if __name__ == "__main__":
    main()
