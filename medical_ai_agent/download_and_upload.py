"""
Automated Download and Upload Pipeline

This script automates the entire process:
1. Download medical guidelines from configured sources
2. Upload PDFs to PostgreSQL vector store
3. Verify successful upload
4. Generate summary report

Usage:
    # Download and upload all guidelines
    python download_and_upload.py --pipeline all
    
    # Download only (no upload)
    python download_and_upload.py --download-only
    
    # Upload existing PDFs
    python download_and_upload.py --upload-only --pdf-dir data/guidelines/
    
    # Full pipeline with verification
    python download_and_upload.py --pipeline all --verify
"""

import asyncio
import sys
import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import json

from data_sources import DataDownloader, MEDICAL_GUIDELINES, print_data_sources_summary
from upload_rag import RAGUploader

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'upload_pipeline_{datetime.now():%Y%m%d_%H%M%S}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class UploadPipeline:
    """Manages the complete download and upload pipeline."""
    
    def __init__(self, base_dir: str = "data"):
        self.base_dir = Path(base_dir)
        self.downloader = DataDownloader(base_dir=base_dir)
        self.rag_uploader = None
        self.results: Dict[str, any] = {
            "start_time": datetime.now(),
            "downloaded": [],
            "uploaded": [],
            "failed": [],
            "summary": {}
        }
    
    async def initialize_uploader(self):
        """Initialize the RAG uploader."""
        logger.info("Initializing RAG uploader...")
        self.rag_uploader = RAGUploader()
        await self.rag_uploader.initialize()
        logger.info("RAG uploader ready")
    
    def download_guidelines(self) -> List[Path]:
        """Download all medical guidelines."""
        logger.info("="*80)
        logger.info("STEP 1: DOWNLOADING MEDICAL GUIDELINES")
        logger.info("="*80)
        
        downloaded_paths = []
        
        for key, source in MEDICAL_GUIDELINES.items():
            logger.info(f"\nProcessing: {source.name}")
            logger.info(f"  URL: {source.url}")
            logger.info(f"  Description: {source.description}")
            
            path = self.downloader.download_source(source)
            
            if path:
                downloaded_paths.append(path)
                self.results["downloaded"].append({
                    "name": source.name,
                    "path": str(path),
                    "url": source.url,
                    "status": "success"
                })
                logger.info(f"  ✓ Downloaded successfully")
            else:
                self.results["failed"].append({
                    "name": source.name,
                    "url": source.url,
                    "stage": "download",
                    "reason": "Download failed or requires manual intervention"
                })
                logger.warning(f"  ✗ Download failed - may require manual download")
        
        logger.info(f"\n✓ Downloaded {len(downloaded_paths)} guideline(s)")
        return downloaded_paths
    
    async def upload_pdfs(self, pdf_paths: List[Path]) -> Dict[str, int]:
        """Upload PDFs to RAG system."""
        logger.info("\n" + "="*80)
        logger.info("STEP 2: UPLOADING TO RAG VECTOR STORE")
        logger.info("="*80)
        
        if not self.rag_uploader:
            await self.initialize_uploader()
        
        upload_stats = {"total_files": 0, "total_chunks": 0, "failed": 0}
        
        # Collect all PDF files
        pdf_files = []
        for path in pdf_paths:
            if path.is_file() and path.suffix.lower() == '.pdf':
                pdf_files.append(path)
            elif path.is_dir():
                pdf_files.extend(path.glob("**/*.pdf"))
        
        logger.info(f"Found {len(pdf_files)} PDF file(s) to upload")
        
        for pdf_file in pdf_files:
            logger.info(f"\nUploading: {pdf_file.name}")
            
            try:
                chunks_uploaded = await self.rag_uploader.upload_pdf(str(pdf_file))
                
                upload_stats["total_files"] += 1
                upload_stats["total_chunks"] += chunks_uploaded
                
                self.results["uploaded"].append({
                    "file": pdf_file.name,
                    "path": str(pdf_file),
                    "chunks": chunks_uploaded,
                    "status": "success"
                })
                
                logger.info(f"  ✓ Uploaded {chunks_uploaded} chunks")
                
            except Exception as e:
                upload_stats["failed"] += 1
                self.results["failed"].append({
                    "file": pdf_file.name,
                    "stage": "upload",
                    "reason": str(e)
                })
                logger.error(f"  ✗ Upload failed: {e}")
        
        logger.info(f"\n✓ Upload complete: {upload_stats['total_files']} files, {upload_stats['total_chunks']} chunks")
        return upload_stats
    
    async def verify_uploads(self) -> bool:
        """Verify that uploads were successful."""
        logger.info("\n" + "="*80)
        logger.info("STEP 3: VERIFYING UPLOADS")
        logger.info("="*80)
        
        if not self.rag_uploader:
            await self.initialize_uploader()
        
        try:
            # Check table contents
            count = await self.rag_uploader.get_document_count()
            logger.info(f"✓ Vector store contains {count} document chunks")
            
            # Test similarity search
            test_query = "What is the protocol for treating hypoglycemia in diabetic patients?"
            logger.info(f"\nTesting similarity search with query:")
            logger.info(f'  "{test_query}"')
            
            results = await self.rag_uploader.similarity_search(test_query, k=2)
            
            if results:
                logger.info(f"✓ Similarity search successful - found {len(results)} relevant documents")
                logger.info("\nTop result preview:")
                logger.info(f"  {results[0].page_content[:200]}...")
                
                self.results["verification"] = {
                    "status": "success",
                    "document_count": count,
                    "search_test": "passed"
                }
                return True
            else:
                logger.warning("✗ Similarity search returned no results")
                self.results["verification"] = {
                    "status": "partial",
                    "document_count": count,
                    "search_test": "no_results"
                }
                return False
                
        except Exception as e:
            logger.error(f"✗ Verification failed: {e}")
            self.results["verification"] = {
                "status": "failed",
                "error": str(e)
            }
            return False
    
    def generate_report(self) -> str:
        """Generate summary report of the pipeline execution."""
        self.results["end_time"] = datetime.now()
        duration = (self.results["end_time"] - self.results["start_time"]).total_seconds()
        
        self.results["summary"] = {
            "duration_seconds": duration,
            "downloaded_count": len(self.results["downloaded"]),
            "uploaded_count": len(self.results["uploaded"]),
            "failed_count": len(self.results["failed"]),
            "total_chunks": sum(item["chunks"] for item in self.results["uploaded"]),
            "verification_status": self.results.get("verification", {}).get("status", "not_run")
        }
        
        report_path = self.base_dir / f"pipeline_report_{self.results['start_time']:%Y%m%d_%H%M%S}.json"
        self.base_dir.mkdir(exist_ok=True)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info("\n" + "="*80)
        logger.info("PIPELINE SUMMARY REPORT")
        logger.info("="*80)
        logger.info(f"Duration: {duration:.1f} seconds")
        logger.info(f"Downloaded: {self.results['summary']['downloaded_count']} files")
        logger.info(f"Uploaded: {self.results['summary']['uploaded_count']} files ({self.results['summary']['total_chunks']} chunks)")
        logger.info(f"Failed: {self.results['summary']['failed_count']} operations")
        logger.info(f"Verification: {self.results['summary']['verification_status']}")
        logger.info(f"\nDetailed report saved to: {report_path}")
        logger.info("="*80)
        
        return str(report_path)
    
    async def run_full_pipeline(self, verify: bool = True):
        """Execute the complete download and upload pipeline."""
        logger.info("\n" + "🚀 " + "="*78)
        logger.info("AIIMS RAG SYSTEM - AUTOMATED DOWNLOAD & UPLOAD PIPELINE")
        logger.info("="*80 + "\n")
        
        print_data_sources_summary()
        
        # Step 1: Download guidelines
        downloaded_paths = self.download_guidelines()
        
        if not downloaded_paths:
            logger.warning("\n⚠️  No files were downloaded. Pipeline stopped.")
            logger.warning("   Some sources may require manual download. See logs above.")
            return
        
        # Step 2: Upload to RAG
        await self.upload_pdfs(downloaded_paths)
        
        # Step 3: Verify (optional)
        if verify:
            await self.verify_uploads()
        
        # Step 4: Generate report
        report_path = self.generate_report()
        
        logger.info("\n✅ Pipeline execution complete!")
        logger.info(f"   Report: {report_path}")
        
        if self.results["summary"]["failed_count"] > 0:
            logger.warning(f"\n⚠️  {self.results['summary']['failed_count']} operation(s) failed. Check the report for details.")
        
        return self.results


async def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Automated download and upload pipeline for AIIMS RAG system"
    )
    
    parser.add_argument(
        "--pipeline",
        choices=["all", "guidelines"],
        help="Run complete pipeline"
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download files without uploading"
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Only upload existing PDFs"
    )
    parser.add_argument(
        "--pdf-dir",
        type=str,
        help="Directory containing PDFs to upload (used with --upload-only)"
    )
    parser.add_argument(
        "--base-dir",
        default="data",
        help="Base directory for data storage (default: data/)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Run verification after upload (default: True)"
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip verification step"
    )
    
    args = parser.parse_args()
    
    pipeline = UploadPipeline(base_dir=args.base_dir)
    
    if args.pipeline:
        # Full pipeline
        verify = not args.no_verify
        await pipeline.run_full_pipeline(verify=verify)
    
    elif args.download_only:
        # Download only
        logger.info("Running download-only mode")
        downloaded = pipeline.download_guidelines()
        logger.info(f"\n✅ Downloaded {len(downloaded)} file(s) to {args.base_dir}/")
        logger.info("   Run with --upload-only to upload these files")
    
    elif args.upload_only:
        # Upload only
        if not args.pdf_dir:
            logger.error("✗ --pdf-dir required with --upload-only")
            sys.exit(1)
        
        pdf_dir = Path(args.pdf_dir)
        if not pdf_dir.exists():
            logger.error(f"✗ Directory not found: {pdf_dir}")
            sys.exit(1)
        
        logger.info(f"Running upload-only mode from: {pdf_dir}")
        await pipeline.initialize_uploader()
        await pipeline.upload_pdfs([pdf_dir])
        
        if not args.no_verify:
            await pipeline.verify_uploads()
        
        pipeline.generate_report()
    
    else:
        # No arguments - show help and data sources
        parser.print_help()
        print("\n")
        print_data_sources_summary()
        print("\n💡 Quick Start:")
        print("   python download_and_upload.py --pipeline all")


if __name__ == "__main__":
    asyncio.run(main())
