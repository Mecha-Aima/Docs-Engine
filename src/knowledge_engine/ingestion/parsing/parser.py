"""
ingestion/parsing  —  DOC-7
===========================
Docling wrapper: turns a raw file path (PDF, DOCX, XLSX, MD, HTML)
into Docling's ConversionResult, which preserves layout, tables,
reading order, and image positions.

Owner: the teammate assigned to DOC-7.
Epic:  Ingestion (DOC-7 through DOC-13)

What belongs here
-----------------
- DoclingParser class (or function) that wraps DocumentConverter
- Format detection: decide which Docling pipeline options to activate
  based on the file extension or MIME type (PDF vs DOCX vs image-heavy)
- OCR toggle: Docling ships a VLM/OCR backend — expose a flag so callers
  can enable it for scanned PDFs without changing the public interface
- Return type: should output a normalised intermediate representation
  that the segmentation layer can consume regardless of input format
"""

from typing import Union
from pathlib import Path
import os

# Specifically restricts underlying PyTorch CV C++ allocations to prevent OOM std::bad_alloc crashes.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, VlmPipelineOptions
from docling.datamodel.document import ConversionResult
from docling.pipeline.vlm_pipeline import VlmPipeline

class DoclingParser:
    """
    Wrapper around Docling's DocumentConverter that normalizes document parsing.
    Handles multiple format detection (PDF, DOCX, MD, etc.) and allows for an OCR toggle
    specifically useful for scanned or image-heavy PDFs.
    """
    
    def __init__(self, ocr_enabled: bool = False):
        """
        Initialize the Docling parser.
        
        Args:
            ocr_enabled: If True, activates Docling's full OCR/VLM backend for scanned
                         or image-heavy PDFs. Defaults to False (fast digital-text mode).
                         Set to True only on GPU-backed cloud workers in production.
        """
        self.ocr_enabled = ocr_enabled
        
        # Configure PDF pipeline dynamically. If OCR is enabled, we use VlmPipelineOptions
        # for the comprehensive Vision-Language Model backend to handle image-heavy/scanned PDFs.
        pipeline_options = VlmPipelineOptions() if self.ocr_enabled else PdfPipelineOptions()
        pipeline_options.do_ocr = self.ocr_enabled
        pipeline_options.do_table_structure = True 
        
        # Explicitly enforce visual extraction of images and tables from the PDF
        pipeline_options.generate_picture_images = True
        pipeline_options.generate_table_images = True 
        
        if self.ocr_enabled: # Include VLM backend for scanned/image-heavy pages
            pipeline_options.vlm_model = "granite_docling"
        
        # Specify all allowed enterprise formats
        allowed_formats = [
            InputFormat.PDF,
            InputFormat.DOCX,
            InputFormat.MD, 
            InputFormat.XLSX,
            InputFormat.PPTX,
            InputFormat.HTML,
            InputFormat.IMAGE,
            InputFormat.CSV,
        ]
        
        # Init converter, securely routing scanned PDFs to the VLM pipeline when activated
        format_options_dict = {}
        if self.ocr_enabled:
            format_options_dict[InputFormat.PDF] = PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options
            )
        else:
            format_options_dict[InputFormat.PDF] = PdfFormatOption(
                pipeline_options=pipeline_options
            )
            
        self.converter = DocumentConverter(
            allowed_formats=allowed_formats,
            format_options=format_options_dict
        )
        
    def parse(self, file_path: Union[str, Path]) -> ConversionResult:
        """
        Parses the document at the given file path into Docling's intermediate representation.
        
        Args:
            file_path: Path to the document file.
            
        Returns:
            ConversionResult (contains '.document' which is the DoclingDocument mapped structure)
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found at path: {file_path}")
            
        result = self.converter.convert(file_path)
        return result

    def _safely_parse(self, file_path: Path) -> Union[ConversionResult, None]:
        """Helper method that traps individual document crashes."""
        try:
            return self.converter.convert(file_path)
        except Exception as e:
            print(f"[DoclingParser Engine] WARNING: Completely failed to parse '{file_path.name}'. Trapped Error: {e}")
            return None

    def parse_batch(
        self, 
        file_paths: list[Union[str, Path]], 
        max_workers: int = 1
    ) -> list[ConversionResult]:
        """
        Robustly parses an entire batch of documents concurrently, managing threading and memory.
        
        Args:
            file_paths: List of files to process.
            max_workers: Safely restricted to 1 by default to prevent std::bad_alloc OOM exceptions 
                         when running the heavy Computer-Vision backend.
        
        Returns:
            A list of ConversionResult objects. Exceptions from bad PDFs are trapped to prevent total pipeline shutdown.
        """
        import concurrent.futures
        
        valid_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._safely_parse, Path(f)): f for f in file_paths}
            
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if res is not None:
                    valid_results.append(res)
                    
        return valid_results

def is_pdf_scanned_image(file_path: Path) -> bool:
    """Checks if a PDF is a pure image scan by checking for digital text layers."""
    if file_path.suffix.lower() != '.pdf':
        return False
        
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        text_length = 0
        for page in doc[:3]:
            text_length += len(page.get_text().strip())
        if text_length < 50:
            return True
        return False
    except ImportError:
        print("[Smart VLM Toggle] 'PyMuPDF' (fitz) is not installed. Defaulting to standard parsing.")
        return False
    except Exception as e:
        print(f"[Smart VLM Toggle] WARNING: Verification failed for '{file_path.name}'. Defaulting to standard parsing. Error: {e}")
        return False
