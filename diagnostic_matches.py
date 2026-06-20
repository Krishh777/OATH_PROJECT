"""
OATH Template Matching Diagnostic
- Check which templates are actually matching
- Test ROI extraction at different coordinates
- Generate visual report
"""

import cv2
import numpy as np
from pdf2image import convert_from_path
import os
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

TEMPLATE_DIR = r'.\model\oath_model\static'
POPPLER_PATH = r'.\poppler-0.68.0\bin'
PDF_FILE = r"C:\Users\Krish\Desktop\onedriveDesktop\PROJECTS\INTERNSHIP_PROJECTS\OATH_PROJECT\input_pdfs\21069_16192469_2021-10-20_OATH.pdf"

def analyze_first_page():
    """Extract and analyze first page"""
    logger.info("\n" + "="*70)
    logger.info("OATH TEMPLATE MATCHING DIAGNOSTIC")
    logger.info("="*70 + "\n")
    
    logger.info(f"📄 Extracting first page from: {os.path.basename(PDF_FILE)}")
    
    try:
        pages = convert_from_path(PDF_FILE, dpi=220, poppler_path=POPPLER_PATH, first_page=1, last_page=1)
        pages[0].save("diagnostic_page.jpg", 'JPEG', quality=95)
        img = cv2.imread("diagnostic_page.jpg")
        logger.info(f"✓ Page extracted: {img.shape[1]}x{img.shape[0]} pixels\n")
    except Exception as e:
        logger.error(f"Failed to extract page: {e}")
        return
    
    # ==================== TEST 1: Check which templates match ====================
    logger.info("TEST 1: Template Matching Analysis")
    logger.info("-" * 70)
    
    template_dir = TEMPLATE_DIR
    if not os.path.exists(template_dir):
        logger.error(f"Template directory not found: {template_dir}")
        return
    
    templates = sorted([f for f in os.listdir(template_dir) if f.endswith('.jpg')])[:100]  # Test first 100
    logger.info(f"Testing {len(templates)} templates...\n")
    
    matches = []
    
    for i, template_name in enumerate(templates, 1):
        template_path = os.path.join(template_dir, template_name)
        template = cv2.imread(template_path)
        
        if template is None:
            continue
        
        try:
            result = cv2.matchTemplate(template, img, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            
            if max_val >= 0.6:
                h, w = template.shape[:2]
                matches.append({
                    'name': template_name,
                    'confidence': max_val,
                    'location': max_loc,
                    'size': (w, h)
                })
                logger.info(f"  ✓ MATCH: {template_name:35s} | Confidence: {max_val:.4f} | Pos: ({max_loc[0]:4d}, {max_loc[1]:4d})")
        except:
            pass
    
    logger.info(f"\n📊 RESULT: {len(matches)} templates matched at threshold 0.6\n")
    
    if not matches:
        logger.warning("❌ NO TEMPLATES MATCHED!")
        logger.info("""
Possible causes:
1. Template images are different format/quality than your PDFs
2. ROI coordinates in code don't match actual template positions
3. Threshold is too strict (try 0.5 or lower)
4. PDF document layout is completely different from templates

Action: Check if template images are from same document source as your PDFs
        """)
        return
    
    # ==================== TEST 2: Test ROI Extraction ====================
    logger.info("TEST 2: ROI Extraction Test")
    logger.info("-" * 70)
    logger.info("Testing text extraction at suggested ROI coordinates...\n")
    
    # Use first matched template
    if matches:
        first_match = matches[0]
        x_pos, y_pos = first_match['location']
        w, h = first_match['size']
        
        logger.info(f"Using first match: {first_match['name']}")
        logger.info(f"Position: ({x_pos}, {y_pos}), Size: {w}x{h}\n")
        
        # Test different ROI positions relative to template
        roi_tests = [
            {
                'name': 'RIGHT of template (default)',
                'roi': (x_pos + w, y_pos, x_pos + w + 200, y_pos + h),
                'offset': (x_pos + w - x_pos, y_pos - y_pos, h, h)
            },
            {
                'name': 'BELOW template',
                'roi': (x_pos, y_pos + h, x_pos + w, y_pos + h + 100),
                'offset': (x_pos - x_pos, y_pos + h - y_pos, w, h)
            },
            {
                'name': 'TOP-RIGHT diagonal',
                'roi': (x_pos + w - 50, y_pos - 50, x_pos + w + 150, y_pos + h + 50),
                'offset': (x_pos + w - 50 - x_pos, y_pos - 50 - y_pos, w, h)
            },
        ]
        
        for test in roi_tests:
            x1, y1, x2, y2 = test['roi']
            
            # Bounds check
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img.shape[1], x2)
            y2 = min(img.shape[0], y2)
            
            if x2 - x1 > 0 and y2 - y1 > 0:
                roi_img = img[y1:y2, x1:x2]
                
                logger.info(f"  📍 {test['name']}")
                logger.info(f"     ROI coords: ({x1}, {y1}) to ({x2}, {y2})")
                logger.info(f"     ROI size: {roi_img.shape[1]}x{roi_img.shape[0]} pixels")
                logger.info(f"     Suggested offset: {test['offset']}\n")
    
    # ==================== TEST 3: Save visualization ====================
    logger.info("TEST 3: Visual Analysis")
    logger.info("-" * 70)
    
    vis_img = img.copy()
    
    for i, match in enumerate(matches[:5], 1):  # Draw top 5 matches
        x, y = match['location']
        w, h = match['size']
        
        # Draw template location
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw suggested ROI area
        roi_x = x + w
        roi_y = y
        roi_x2 = x + w + 200
        roi_y2 = y + h
        cv2.rectangle(vis_img, (roi_x, roi_y), (roi_x2, roi_y2), (0, 0, 255), 2)
        
        # Label
        cv2.putText(vis_img, f"{i}. {match['name']}", (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis_img, f"ROI", (roi_x, roi_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    cv2.imwrite("diagnostic_matches.jpg", vis_img)
    logger.info("✓ Visualization saved: diagnostic_matches.jpg")
    logger.info("  (Green box = template, Red box = text extraction ROI)\n")
    
    # ==================== RECOMMENDATIONS ====================
    logger.info("="*70)
    logger.info("RECOMMENDATIONS")
    logger.info("="*70 + "\n")
    
    if matches:
        logger.info(f"✅ Templates ARE matching! {len(matches)} matches found at threshold 0.6")
        logger.info("""
Next steps:
1. Open diagnostic_matches.jpg to see where templates are found
2. Check if the RED boxes (ROI areas) contain inventor names
3. If RED boxes are in wrong position, adjust ROI coordinates in oath_fast.py
4. Test with lower threshold (0.5 or 0.4) to catch more matches

Current ROI offsets in code:
- legal templates: roi = (124, 51, 380, 81)  <- Check if this is correct
- Try: roi = (x_pos + w, y_pos, x_pos + w + 200, y_pos + h)
        """)
    else:
        logger.warning("""
❌ NO TEMPLATES MATCHING - This is the problem!

Your template images don't match your PDF documents.

Solutions:
1. Verify template images are from the SAME document source as your PDFs
2. Check if templates are high-quality and same DPI as your PDFs
3. Create new template images from your actual PDF pages
4. Or: Try lowering threshold from 0.6 to 0.3-0.5

Ask the project manager:
- "Are these template images from the same document source?"
- "Have the documents changed format since templates were created?"
        """)
    
    logger.info("="*70 + "\n")

if __name__ == "__main__":
    analyze_first_page()
