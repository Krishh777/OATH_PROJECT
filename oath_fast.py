"""
OATH Document Processor - CORRECTED ROI VERSION
- Fixed ROI coordinates based on actual document layout
- Text extraction BELOW templates, not to the right
- Improved OCR preprocessing
"""

import cv2
import numpy as np
from pdf2image import convert_from_path
import os
import time
import json
from paddleocr import PaddleOCR
import shutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# ==================== CONFIGURATION ====================
class Config:
    DPI = 220
    THRESHOLD = 0.6
    MIN_VERTICAL_DISTANCE = 100
    POPPLER_PATH = r'.\poppler-0.68.0\bin'
    MODEL_PATH = r'.\model\oath_model\static'
    LOG_LEVEL = logging.INFO
    MAX_TEMPLATE_CHECK = 100  # Increased for better coverage
    ENABLE_PARALLEL = True

logging.basicConfig(
    level=Config.LOG_LEVEL,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== GLOBAL OCR ====================
class OCREngine:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    logger.info("Initializing PaddleOCR...")
                    cls._instance = super().__new__(cls)
                    cls._instance._init_ocr()
        return cls._instance
    
    def _init_ocr(self):
        """Initialize OCR engine"""
        try:
            self.ocr = PaddleOCR(
                use_angle_cls=False,
                lang='en',
                use_space_char=True,
                use_gpu=False
            )
            logger.info("✓ PaddleOCR ready")
        except Exception as e:
            logger.error(f"PaddleOCR init failed: {e}")
            self.ocr = None
    
    def extract_text(self, image: np.ndarray) -> str:
        try:
            if self.ocr is None:
                return ""
            result = self.ocr.ocr(image)
            if result and result[0]:
                # Get all text lines and concatenate
                texts = [line[1][0] for line in result[0]]
                # Return first line only (most confident)
                return texts[0] if texts else ""
            return ""
        except Exception as e:
            logger.debug(f"OCR failed: {e}")
            return ""

# ==================== TEMPLATE CACHE ====================
class TemplateCache:
    def __init__(self, template_dir: str):
        self.template_dir = template_dir
        self.cache = {}
        self._lock = threading.Lock()
    
    def get(self, filename: str) -> Optional[np.ndarray]:
        if filename in self.cache:
            return self.cache[filename]
        
        path = os.path.join(self.template_dir, filename)
        try:
            if not os.path.exists(path):
                return None
            img = cv2.imread(path)
            if img is not None:
                with self._lock:
                    self.cache[filename] = img
            return img
        except:
            return None

# ==================== IMAGE PREPROCESSING ====================
def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Aggressive preprocessing for better OCR"""
    try:
        # Convert to grayscale
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Upscale if too small (better OCR on larger images)
        if img.shape[0] < 50 or img.shape[1] < 50:
            img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        
        # Enhance contrast (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        
        # Denoise
        img = cv2.medianBlur(img, 3)
        
        # Binarize for text
        _, img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)
        
        return img
    except:
        return img

# ==================== ROI EXTRACTION ====================
def extract_roi_text(img: np.ndarray, roi: Tuple[int, int, int, int]) -> str:
    """Extract text from ROI with better error handling"""
    try:
        # Validate and clip coordinates
        y1 = max(0, min(roi[1], img.shape[0]))
        y2 = max(0, min(roi[3], img.shape[0]))
        x1 = max(0, min(roi[0], img.shape[1]))
        x2 = max(0, min(roi[2], img.shape[1]))
        
        # Check minimum size
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return ""
        
        roi_img = img[y1:y2, x1:x2]
        
        # Preprocess
        roi_img = preprocess_image(roi_img)
        
        ocr_engine = OCREngine()
        text = ocr_engine.extract_text(roi_img)
        
        return text.strip() if text else ""
    except Exception as e:
        logger.debug(f"ROI extraction failed: {e}")
        return ""

# ==================== TEMPLATE MATCHING ====================
def search_template_fast(
    template: np.ndarray,
    image: np.ndarray,
    threshold: float,
    roi_offset: Tuple[int, int, int, int]
) -> List[str]:
    """Fast template matching with ROI extraction"""
    if template is None or image.shape[0] < template.shape[0]:
        return []
    
    try:
        result = cv2.matchTemplate(template, image, cv2.TM_CCOEFF_NORMED)
        locations = np.where(result >= threshold)
        
        if len(locations[0]) == 0:
            return []
        
        points = list(zip(locations[1], locations[0]))
        
        # Filter duplicates (vertical distance > 100px)
        filtered_points = []
        for i, pt in enumerate(points):
            if i == 0 or (pt[1] - filtered_points[-1][1]) > 100:
                filtered_points.append(pt)
        
        values = []
        h, w = template.shape[:2]
        
        # Extract from each match
        for pt in filtered_points[:3]:
            # Calculate ROI: BELOW the template
            x1 = pt[0] + roi_offset[0]
            y1 = pt[1] + roi_offset[1]  # START BELOW template
            x2 = pt[0] + w + roi_offset[2]
            y2 = pt[1] + h + roi_offset[3]  # END BELOW
            
            text = extract_roi_text(image, (x1, y1, x2, y2))
            if text and len(text) > 2:  # Filter out noise
                values.append(text)
        
        return values
    except:
        return []

# ==================== PARALLEL TEMPLATE SEARCH ====================
def search_template_parallel(
    templates_list: List[str],
    image: np.ndarray,
    threshold: float,
    roi_offset: Tuple[int, int, int, int],
    template_cache: TemplateCache,
    max_workers: int = 4
) -> List[str]:
    """Search multiple templates in parallel"""
    
    if Config.ENABLE_PARALLEL:
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for template_name in templates_list[:Config.MAX_TEMPLATE_CHECK]:
                template = template_cache.get(template_name)
                if template is not None:
                    future = executor.submit(
                        search_template_fast,
                        template,
                        image,
                        threshold,
                        roi_offset
                    )
                    futures[future] = template_name
            
            # Return on first match
            for future in as_completed(futures):
                values = future.result()
                if values:
                    return values
        
        return results
    else:
        for template_name in templates_list[:Config.MAX_TEMPLATE_CHECK]:
            template = template_cache.get(template_name)
            if template is not None:
                values = search_template_fast(template, image, threshold, roi_offset)
                if values:
                    return values
        return []

# ==================== DYNAMIC TEMPLATE GENERATION ====================
def generate_template_list(prefix: str, count: int) -> List[str]:
    """Generate template names"""
    templates = []
    for i in range(count):
        if i == 0:
            templates.append(f"{prefix}.jpg")
        else:
            templates.append(f"{prefix}{i}.jpg")
    return templates

# ==================== INVENTOR EXTRACTION ====================
def extract_inventors(
    img: np.ndarray,
    template_cache: TemplateCache
) -> Dict[str, str]:
    """
    Extract inventors using optimized template matching
    CORRECTED: ROI offsets point BELOW templates for inventor names
    """
    inventors = {}
    counter = 1
    
    # CORRECTED TEMPLATE HIERARCHY with fixed ROI coordinates
    templates_hierarchy = [
        {
            'name': 'legal_templates',
            'templates': generate_template_list('legal', 221),
            'roi': (0, 30, 250, 80),  # BELOW the "LEGAL NAME OF INVENTOR" label
            'threshold': 0.6,
            'parallel': True
        },
        {
            'name': 'full_name',
            'templates': ['full_name.jpg'],
            'roi': (0, 30, 300, 80),
            'threshold': 0.6,
            'parallel': False
        },
        {
            'name': 'german',
            'templates': ['german_first_inventor.jpg', 'german_second_inventor.jpg'],
            'roi_list': [(0, 30, 250, 80), (0, 30, 250, 80)],
            'threshold': 0.6,
            'parallel': False
        },
        {
            'name': 'no_auth',
            'templates': ['no_auth.jpg', 'no_auth_legal.jpg', 'no_auth1.jpg'],
            'roi_list': [(0, 30, 250, 80), (0, 30, 250, 80), (0, 30, 250, 80)],
            'threshold': 0.6,
            'parallel': False
        },
        {
            'name': 'lnoi',
            'templates': ['lnoi_legal_1.jpg', 'lnoi_legal_2.jpg', 'lnoi_legal_3.jpg'],
            'roi': (0, 30, 250, 80),
            'threshold': 0.7,
            'parallel': False
        },
    ]
    
    # Try each hierarchy
    for hierarchy in templates_hierarchy:
        if 'roi_list' in hierarchy:
            for i, template_name in enumerate(hierarchy['templates']):
                template = template_cache.get(template_name)
                if template is None:
                    continue
                
                roi = hierarchy['roi_list'][i] if i < len(hierarchy['roi_list']) else hierarchy['roi_list'][0]
                values = search_template_fast(template, img, hierarchy['threshold'], roi)
                
                for value in values:
                    inventors[f'inventor_{counter}'] = value
                    counter += 1
                
                if values:
                    return inventors
        else:
            if hierarchy.get('parallel', False):
                values = search_template_parallel(
                    hierarchy['templates'],
                    img,
                    hierarchy['threshold'],
                    hierarchy['roi'],
                    template_cache
                )
            else:
                values = []
                for template_name in hierarchy['templates']:
                    template = template_cache.get(template_name)
                    if template is not None:
                        values = search_template_fast(template, img, hierarchy['threshold'], hierarchy['roi'])
                        if values:
                            break
            
            if values:
                for value in values:
                    inventors[f'inventor_{counter}'] = value
                    counter += 1
                return inventors
    
    return inventors

# ==================== FOLDER CREATION ====================
def create_folder_structure(output_path: str, doc_name: str) -> Dict[str, str]:
    folders = {
        'main': f'{output_path}/OATH/{doc_name}',
        'output': f'{output_path}/OATH/{doc_name}/output',
        'preprocess': f'{output_path}/OATH/{doc_name}/preprocess',
        'upload': f'{output_path}/OATH/{doc_name}/upload'
    }
    for folder in folders.values():
        Path(folder).mkdir(parents=True, exist_ok=True)
    return folders

# ==================== PDF PROCESSING ====================
def process_pdf_to_json(
    pdf_path: str,
    output_path: str,
    template_cache: TemplateCache
) -> Dict[str, any]:
    """Process single PDF"""
    pdf_name = os.path.basename(pdf_path)
    folders = create_folder_structure(output_path, pdf_name)
    
    logger.info(f"Processing: {pdf_name}")
    start_time = time.time()
    
    try:
        logger.info(f"Converting PDF to images...")
        pages = convert_from_path(
            pdf_path,
            dpi=Config.DPI,
            poppler_path=Config.POPPLER_PATH
        )
        
        result_data = {
            'filename': pdf_name,
            'total_pages': len(pages),
            'inventors': {},
            'page_inventions': {}
        }
        
        for page_idx, page_img in enumerate(pages):
            logger.info(f"  Page {page_idx + 1}/{len(pages)}...")
            
            img_path = os.path.join(folders['preprocess'], f"page_{page_idx}.jpg")
            page_img.save(img_path, 'JPEG', quality=95)  # Higher quality for OCR
            
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            page_inventors = extract_inventors(img, template_cache)
            
            if page_inventors:
                result_data['page_inventions'][f'page_{page_idx}'] = page_inventors
                result_data['inventors'].update(page_inventors)
                logger.info(f"    Found {len(page_inventors)} inventor(s)")
            
            del img, page_img
        
        # Save JSON
        output_file = os.path.join(
            folders['output'],
            pdf_name.replace('.pdf', '.json').replace('.PDF', '.json')
        )
        with open(output_file, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        elapsed = time.time() - start_time
        logger.info(f"✓ Completed in {elapsed:.2f}s - Found {len(result_data['inventors'])} total inventors\n")
        
        # Move PDF
        try:
            shutil.move(pdf_path, os.path.join(folders['upload'], pdf_name))
        except:
            pass
        
        return result_data
    
    except Exception as e:
        logger.error(f"✗ Failed: {e}")
        return {}

# ==================== MAIN ====================
def run_oath_processor(pdf_folder: str, output_path: str, filter_keyword: str = "OATH") -> None:
    logger.info(f"{'='*60}")
    logger.info(f"OATH Document Processor (CORRECTED ROI)")
    logger.info(f"Threshold: {Config.THRESHOLD}")
    logger.info(f"{'='*60}\n")
    
    overall_start = time.time()
    
    if not os.path.exists(pdf_folder):
        logger.error(f"Input folder not found: {pdf_folder}")
        return
    
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    if not os.path.exists(Config.MODEL_PATH):
        logger.error(f"Template dir not found: {Config.MODEL_PATH}")
        return
    
    template_cache = TemplateCache(Config.MODEL_PATH)
    
    pdf_files = [f for f in os.listdir(pdf_folder) 
                 if (f.endswith('.pdf') or f.endswith('.PDF')) and filter_keyword in f]
    
    logger.info(f"Found {len(pdf_files)} OATH PDF(s)\n")
    
    if not pdf_files:
        return
    
    successful = 0
    total_inventors = 0
    
    for i, pdf_file in enumerate(pdf_files, 1):
        logger.info(f"[{i}/{len(pdf_files)}] {pdf_file}")
        pdf_path = os.path.join(pdf_folder, pdf_file)
        result = process_pdf_to_json(pdf_path, output_path, template_cache)
        if result and result['inventors']:
            successful += 1
            total_inventors += len(result['inventors'])
    
    elapsed = time.time() - overall_start
    logger.info(f"\n{'='*60}")
    logger.info(f"✓ Processing Complete")
    logger.info(f"Total time: {elapsed:.2f}s")
    logger.info(f"Processed: {len(pdf_files)} PDFs")
    logger.info(f"Successful: {successful} PDFs with inventors found")
    logger.info(f"Total inventors extracted: {total_inventors}")
    logger.info(f"{'='*60}\n")

if __name__ == "__main__":
    input_folder = r"C:\Users\Krish\Desktop\onedriveDesktop\PROJECTS\INTERNSHIP_PROJECTS\OATH_PROJECT\input_pdfs"
    output_folder = r"C:\Users\Krish\Desktop\onedriveDesktop\PROJECTS\INTERNSHIP_PROJECTS\OATH_PROJECT\output"
    
    run_oath_processor(input_folder, output_folder, filter_keyword="OATH")
