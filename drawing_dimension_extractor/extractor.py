import os
import re
import json
import cv2
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

# Initialize EasyOCR reader lazily to avoid startup overhead if not used
_easyocr_reader = None

def get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        print("Initializing EasyOCR reader (this may download model files on first run)...")
        # Initialize reader for English language
        _easyocr_reader = easyocr.Reader(['en'], gpu=False)
    return _easyocr_reader


def extract_dimensions_vector(pdf_path):
    """
    Extracts dimensions from a vector-based PDF by analyzing vector line drawings 
    and native text objects inside the PDF.
    """
    doc = pymupdf.open(pdf_path)
    results = []
    
    for page_idx, page in enumerate(doc):
        # 1. Extract words (text blocks)
        words = page.get_text("words") # list of tuples: (x0, y0, x1, y1, "text", block_no, line_no, word_no)
        labeled_dimensions = []
        
        # Simple regex to find numbers (could be like "30", "45.5", "⌀15", "R5.0")
        num_pattern = re.compile(r'([⌀Rø]?)?\s*(\d+(?:\.\d+)?)')
        
        for w in words:
            x0, y0, x1, y1, text, b_no, l_no, w_no = w
            text = text.strip()
            match = num_pattern.search(text)
            if match:
                prefix = match.group(1) or ""
                val_str = match.group(2)
                try:
                    val = float(val_str)
                    if val.is_integer():
                        val = int(val)
                    # Store candidate text
                    labeled_dimensions.append({
                        'text': text,
                        'value': val,
                        'prefix': prefix,
                        'bbox': (x0, y0, x1, y1),
                        'center': ((x0+x1)/2, (y0+y1)/2)
                    })
                except ValueError:
                    continue
        
        # 2. Extract drawing lines
        drawings = page.get_drawings()
        lines = []
        for d in drawings:
            for item in d["items"]:
                if item[0] == "l": # line segment
                    p1, p2 = item[1], item[2]
                    lines.append((p1.x, p1.y, p2.x, p2.y))
                elif item[0] == "c" and len(item) >= 5: # Bezier curve (often used for dimension lines/arrows in PDF)
                    p1, p4 = item[1], item[4]
                    lines.append((p1.x, p1.y, p4.x, p4.y))
                elif item[0] == "re": # rectangle
                    r = item[1] # rect bounding box
                    lines.append((r.x0, r.y0, r.x1, r.y0))
                    lines.append((r.x1, r.y0, r.x1, r.y1))
                    lines.append((r.x1, r.y1, r.x0, r.y1))
                    lines.append((r.x0, r.y1, r.x0, r.y0))
        
        # Classify lines as horizontal or vertical
        h_lines = []
        v_lines = []
        tol = 3.0 # tolerance for being parallel to axes
        for x1, y1, x2, y2 in lines:
            # Calculate length
            length = ((x1 - x2)**2 + (y1 - y2)**2)**0.5
            if length < 10.0:
                continue
            if abs(y1 - y2) < tol:
                h_lines.append((min(x1, x2), max(x1, x2), (y1 + y2)/2))
            elif abs(x1 - x2) < tol:
                v_lines.append((min(y1, y2), max(y1, y2), (x1 + x2)/2))
                
        # 3. Associate labels with lines
        # For each label, find the closest horizontal or vertical line segment
        associated_segments = []
        
        for ld in labeled_dimensions:
            tx, ty = ld['center']
            min_dist = float('inf')
            best_seg = None
            best_type = None # "H" or "V"
            
            # Check horizontal lines
            for x_min, x_max, y_coord in h_lines:
                # Is the label's center within the horizontal span (with a margin)?
                if x_min - 15 <= tx <= x_max + 15:
                    dist = abs(ty - y_coord)
                    if dist < min_dist:
                        min_dist = dist
                        best_seg = (x_min, x_max, y_coord)
                        best_type = "H"
            
            # Check vertical lines
            for y_min, y_max, x_coord in v_lines:
                # Is the label's center within the vertical span (with a margin)?
                if y_min - 15 <= ty <= y_max + 15:
                    dist = abs(tx - x_coord)
                    if dist < min_dist:
                        min_dist = dist
                        best_seg = (y_min, y_max, x_coord)
                        best_type = "V"
                        
            # If closest segment is within a threshold, associate it
            if best_seg and min_dist < 25: # 25 points threshold
                associated_segments.append({
                    'type': best_type,
                    'coord': best_seg[2],
                    'start': best_seg[0],
                    'end': best_seg[1],
                    'text': ld['text'],
                    'value': ld['value'],
                    'prefix': ld['prefix']
                })
        
        # If we didn't find any dimensions or lines, this might be a scanned PDF
        if not associated_segments:
            continue
            
        # 4. Group collinear segments and find totals
        # Group H segments by Y coord (within tolerance of 5.0)
        h_groups = {}
        for seg in [s for s in associated_segments if s['type'] == "H"]:
            y = seg['coord']
            placed = False
            for gy in h_groups:
                if abs(gy - y) < 5.0:
                    h_groups[gy].append(seg)
                    placed = True
                    break
            if not placed:
                h_groups[y] = [seg]
                
        # Group V segments by X coord (within tolerance of 5.0)
        v_groups = {}
        for seg in [s for s in associated_segments if s['type'] == "V"]:
            x = seg['coord']
            placed = False
            for gx in v_groups:
                if abs(gx - x) < 5.0:
                    v_groups[gx].append(seg)
                    placed = True
                    break
            if not placed:
                v_groups[x] = [seg]
                
        # Process groups to find contiguous segments and sum them up
        final_dimensions = []
        
        # Track all unique dimensions found
        for seg in associated_segments:
            dim_type = "horizontal" if seg['type'] == "H" else "vertical"
            if seg['prefix'] in ['⌀', 'ø']:
                dim_type = "diameter"
            elif seg['prefix'] == 'R':
                dim_type = "radial"
                
            final_dimensions.append({
                'type': dim_type,
                'label': f"{seg['type']} Segment ({seg['text']})",
                'values': [seg['value']],
                'is_total_labeled': True,
                'labeled_total': seg['value'],
                'calculated_total': seg['value'],
                'source': 'labeled'
            })
            
        # Helper to find sum of collinear segments
        def find_totals_in_groups(groups, is_horizontal):
            dir_name = "horizontal" if is_horizontal else "vertical"
            for coord, seg_list in groups.items():
                if len(seg_list) <= 1:
                    continue
                # Sort by start coordinate
                seg_list = sorted(seg_list, key=lambda s: s['start'])
                
                # Check for contiguous chains
                chains = []
                current_chain = [seg_list[0]]
                
                for next_seg in seg_list[1:]:
                    prev_seg = current_chain[-1]
                    # If the end of the previous segment is close to the start of the next segment
                    # (we check for overlap or small gap)
                    if next_seg['start'] - prev_seg['end'] < 8.0:
                        current_chain.append(next_seg)
                    else:
                        chains.append(current_chain)
                        current_chain = [next_seg]
                chains.append(current_chain)
                
                for chain in chains:
                    if len(chain) > 1:
                        chain_start = chain[0]['start']
                        chain_end = chain[-1]['end']
                        total_sum = sum(s['value'] for s in chain)
                        
                        # Check if there is already an overall dimension covering this range
                        # We search seg_list for a single segment that covers [chain_start, chain_end] within tolerance
                        has_overall = False
                        for s in seg_list:
                            if abs(s['start'] - chain_start) < 10.0 and abs(s['end'] - chain_end) < 10.0:
                                # Ensure we don't match a sub-segment if the chain has only 2 elements
                                if len(chain) == 2 and (s == chain[0] or s == chain[1]):
                                    continue
                                has_overall = True
                                break
                                
                        # If no overall dimension exists, we found a missing overall dimension!
                        if not has_overall:
                            segment_vals = [s['value'] for s in chain]
                            segment_strs = " + ".join(str(v) for v in segment_vals)
                            final_dimensions.append({
                                'type': dir_name,
                                'label': f"Overall {dir_name} (Calculated from segments)",
                                'values': segment_vals,
                                'is_total_labeled': False,
                                'labeled_total': None,
                                'calculated_total': total_sum,
                                'source': f"calculated ({segment_strs})"
                            })
                            
        find_totals_in_groups(h_groups, is_horizontal=True)
        find_totals_in_groups(v_groups, is_horizontal=False)
        
        # Find drawing name / number from text
        part_name = "Unknown Part"
        drawing_no = "Unknown Drawing"
        
        text_lines = []
        dict_data = page.get_text("dict")
        for block in dict_data["blocks"]:
            if "lines" in block:
                for line in block["lines"]:
                    line_text = "".join(span["text"] for span in line["spans"]).strip()
                    text_lines.append(line_text)
                    
        for line in text_lines:
            if "PART NAME" in line.upper():
                part_name = line.split(":")[-1].strip() if ":" in line else line.replace("PART NAME", "").strip()
            elif "DRAWING NO" in line.upper():
                drawing_no = line.split(":")[-1].strip() if ":" in line else line.replace("DRAWING NO", "").strip()
                
        results.append({
            'page': page_idx + 1,
            'part_name': part_name,
            'drawing_number': drawing_no,
            'dimensions': final_dimensions
        })
        
    return results


def extract_dimensions_scanned(pdf_path):
    """
    Fallback for scanned PDFs: converts PDF pages to high-resolution images,
    runs local EasyOCR to detect text labels, runs OpenCV to detect lines,
    and applies geometric heuristics to match and calculate missing total dimensions.
    """
    doc = pymupdf.open(pdf_path)
    results = []
    
    reader = get_easyocr_reader()
    
    for page_idx, page in enumerate(doc):
        # 1. Render page to a high-res image (300 DPI)
        pix = page.get_pixmap(dpi=300)
        img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.h, pix.w, pix.n))
        # Convert RGB to BGR for OpenCV
        img = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(img_data, cv2.COLOR_GRAY2BGR)
        
        # 2. Run EasyOCR to detect texts and bounding boxes
        ocr_results = reader.readtext(img)
        labeled_dimensions = []
        
        # Simple regex to find numbers (could be like "30", "45.5", "⌀15", "R5.0")
        num_pattern = re.compile(r'([⌀Rø]?)?\s*(\d+(?:\.\d+)?)')
        
        part_name = "Unknown Part"
        drawing_no = "Unknown Drawing"
        
        for bbox, text, conf in ocr_results:
            text = text.strip()
            # Check for part name or drawing number in OCR text
            if "PART NAME" in text.upper():
                part_name = text.split(":")[-1].strip() if ":" in text else text.replace("PART NAME", "").strip()
            elif "DRAWING NO" in text.upper():
                drawing_no = text.split(":")[-1].strip() if ":" in text else text.replace("DRAWING NO", "").strip()
                
            match = num_pattern.search(text)
            if match:
                prefix = match.group(1) or ""
                val_str = match.group(2)
                try:
                    val = float(val_str)
                    if val.is_integer():
                        val = int(val)
                    # Compute center of the box
                    pts = np.array(bbox)
                    center_x = float(np.mean(pts[:, 0]))
                    center_y = float(np.mean(pts[:, 1]))
                    
                    labeled_dimensions.append({
                        'text': text,
                        'value': val,
                        'prefix': prefix,
                        'center': (center_x, center_y),
                        'bbox': bbox
                    })
                except ValueError:
                    continue
                    
        # 3. Use OpenCV to detect lines (Canny + HoughLinesP)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        hough_lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=40, maxLineGap=15)
        
        lines = []
        if hough_lines is not None:
            for l in hough_lines:
                coords = l.flatten()
                if len(coords) == 4:
                    x1, y1, x2, y2 = coords
                    lines.append((x1, y1, x2, y2))
                
        # Classify lines as horizontal or vertical
        h_lines = []
        v_lines = []
        tol = 5.0 # pixel tolerance for scanned images
        for x1, y1, x2, y2 in lines:
            if abs(y1 - y2) < tol:
                h_lines.append((min(x1, x2), max(x1, x2), (y1 + y2)/2))
            elif abs(x1 - x2) < tol:
                v_lines.append((min(y1, y2), max(y1, y2), (x1 + x2)/2))
                
        # 4. Associate OCR labels with OpenCV lines
        associated_segments = []
        pixel_threshold = 40.0 # higher pixel threshold for 300 DPI image
        
        for ld in labeled_dimensions:
            tx, ty = ld['center']
            min_dist = float('inf')
            best_seg = None
            best_type = None
            
            # Check horizontal lines
            for x_min, x_max, y_coord in h_lines:
                if x_min - 30 <= tx <= x_max + 30:
                    dist = abs(ty - y_coord)
                    if dist < min_dist:
                        min_dist = dist
                        best_seg = (x_min, x_max, y_coord)
                        best_type = "H"
            
            # Check vertical lines
            for y_min, y_max, x_coord in v_lines:
                if y_min - 30 <= ty <= y_max + 30:
                    dist = abs(tx - x_coord)
                    if dist < min_dist:
                        min_dist = dist
                        best_seg = (y_min, y_max, x_coord)
                        best_type = "V"
                        
            if best_seg and min_dist < pixel_threshold:
                associated_segments.append({
                    'type': best_type,
                    'coord': best_seg[2],
                    'start': best_seg[0],
                    'end': best_seg[1],
                    'text': ld['text'],
                    'value': ld['value'],
                    'prefix': ld['prefix']
                })
                
        # 5. Group collinear segments and find totals
        h_groups = {}
        for seg in [s for s in associated_segments if s['type'] == "H"]:
            y = seg['coord']
            placed = False
            for gy in h_groups:
                if abs(gy - y) < 15.0: # pixel tolerance
                    h_groups[gy].append(seg)
                    placed = True
                    break
            if not placed:
                h_groups[y] = [seg]
                
        v_groups = {}
        for seg in [s for s in associated_segments if s['type'] == "V"]:
            x = seg['coord']
            placed = False
            for gx in v_groups:
                if abs(gx - x) < 15.0:
                    v_groups[gx].append(seg)
                    placed = True
                    break
            if not placed:
                v_groups[x] = [seg]
                
        # Process groups to find contiguous segments and sum them up
        final_dimensions = []
        
        for seg in associated_segments:
            dim_type = "horizontal" if seg['type'] == "H" else "vertical"
            if seg['prefix'] in ['⌀', 'ø']:
                dim_type = "diameter"
            elif seg['prefix'] == 'R':
                dim_type = "radial"
                
            final_dimensions.append({
                'type': dim_type,
                'label': f"{seg['type']} Segment ({seg['text']})",
                'values': [seg['value']],
                'is_total_labeled': True,
                'labeled_total': seg['value'],
                'calculated_total': seg['value'],
                'source': 'labeled'
            })
            
        def find_totals_in_groups(groups, is_horizontal):
            dir_name = "horizontal" if is_horizontal else "vertical"
            for coord, seg_list in groups.items():
                if len(seg_list) <= 1:
                    continue
                # Sort by start coordinate
                seg_list = sorted(seg_list, key=lambda s: s['start'])
                
                chains = []
                current_chain = [seg_list[0]]
                
                for next_seg in seg_list[1:]:
                    prev_seg = current_chain[-1]
                    # Check if gaps between segments are small (within 20 pixels)
                    if next_seg['start'] - prev_seg['end'] < 25.0:
                        current_chain.append(next_seg)
                    else:
                        chains.append(current_chain)
                        current_chain = [next_seg]
                chains.append(current_chain)
                
                for chain in chains:
                    if len(chain) > 1:
                        chain_start = chain[0]['start']
                        chain_end = chain[-1]['end']
                        total_sum = sum(s['value'] for s in chain)
                        
                        has_overall = False
                        for s in seg_list:
                            if abs(s['start'] - chain_start) < 30.0 and abs(s['end'] - chain_end) < 30.0:
                                if len(chain) == 2 and (s == chain[0] or s == chain[1]):
                                    continue
                                has_overall = True
                                break
                                
                        if not has_overall:
                            segment_vals = [s['value'] for s in chain]
                            segment_strs = " + ".join(str(v) for v in segment_vals)
                            final_dimensions.append({
                                'type': dir_name,
                                'label': f"Overall {dir_name} (Calculated from segments)",
                                'values': segment_vals,
                                'is_total_labeled': False,
                                'labeled_total': None,
                                'calculated_total': total_sum,
                                'source': f"calculated ({segment_strs})"
                            })
                            
        find_totals_in_groups(h_groups, is_horizontal=True)
        find_totals_in_groups(v_groups, is_horizontal=False)
        
        results.append({
            'page': page_idx + 1,
            'part_name': part_name,
            'drawing_number': drawing_no,
            'dimensions': final_dimensions
        })
        
    return results


def extract_dimensions_gemini(pdf_path, api_key=None):
    """
    Extracts dimensions and calculates totals using the Google GenAI SDK.
    Renders PDF pages to images and prompts Gemini for semantic layout analysis.
    """
    from google import genai
    from google.genai import types
    
    # Initialize Client
    if api_key:
        client = genai.Client(api_key=api_key)
    else:
        # Falls back to GEMINI_API_KEY env var
        client = genai.Client()
        
    doc = pymupdf.open(pdf_path)
    results = []
    
    for page_idx, page in enumerate(doc):
        # Render PDF page to a temporary image file
        pix = page.get_pixmap(dpi=300)
        temp_img_path = f"temp_page_{page_idx}.png"
        pix.save(temp_img_path)
        
        image = Image.open(temp_img_path)
        
        prompt = """
        You are an expert mechanical engineering drawing parser.
        Analyze the attached 2D part drawing image and extract all dimensions.
        
        Follow these steps:
        1. Identify the part name and drawing number from the title block.
        2. Identify all dimension values labeled on the drawing (e.g. "30", "40", "25", "⌀15").
        3. Identify if there are sequential segment dimensions (e.g. collinear segments) along any axis where the overall dimension is NOT explicitly labeled.
           For example:
           - Along the horizontal axis, if there are multiple contiguous segments (e.g., 30, 40, and 30) but no single line labeled with the total width (100).
           - Along the vertical axis, if there are segments (e.g., 25 and 25) but no overall height label (50).
           In such cases, add the segments up to calculate the overall dimension, and label it as a calculated overall dimension.
           
        Return the result strictly in JSON format matching this schema:
        {
          "part_name": "Name of the part from the title block",
          "drawing_number": "Drawing number or ID from the title block",
          "dimensions": [
            {
              "type": "horizontal" | "vertical" | "diameter" | "radial" | "angular",
              "label": "Description of what this dimension measures (e.g., 'Left Segment', 'Overall Width')",
              "values": [number_1, number_2, ...],
              "is_total_labeled": true | false,
              "labeled_total": number | null,
              "calculated_total": number,
              "source": "labeled" | "calculated (30 + 40 + 30)"
            }
          ]
        }
        """
        
        print(f"Sending page {page_idx+1} to Gemini API...")
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[image, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1
            )
        )
        
        # Clean up temporary file
        try:
            image.close()
            os.remove(temp_img_path)
        except Exception:
            pass
            
        try:
            data = json.loads(response.text)
            data['page'] = page_idx + 1
            results.append(data)
        except json.JSONDecodeError as e:
            print(f"Error parsing Gemini response: {e}")
            print(f"Raw response: {response.text}")
            
    return results


def save_to_excel(extracted_data, output_path="extracted_dimensions.xlsx"):
    """
    Saves the extracted dimension dictionary list into an Excel file.
    Creates a detailed table and applies formatting for readability.
    """
    rows = []
    for page_data in extracted_data:
        part_name = page_data.get('part_name', 'Unknown')
        drawing_no = page_data.get('drawing_number', 'Unknown')
        page_num = page_data.get('page', 1)
        
        for dim in page_data.get('dimensions', []):
            rows.append({
                'Page': page_num,
                'Part Name': part_name,
                'Drawing No': drawing_no,
                'Dimension Type': dim.get('type', 'unknown').capitalize(),
                'Label/Description': dim.get('label', ''),
                'Segment Values': ", ".join(str(v) for v in dim.get('values', [])),
                'Is Total Labeled': "Yes" if dim.get('is_total_labeled', True) else "No",
                'Labeled Total': dim.get('labeled_total', ''),
                'Calculated Total': dim.get('calculated_total', ''),
                'Source': dim.get('source', 'labeled')
            })
            
    df = pd.DataFrame(rows)
    
    # Save using openpyxl for formatting
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Dimensions')
        
        # Style sheet
        workbook = writer.book
        worksheet = writer.sheets['Dimensions']
        
        # Auto-fit columns
        for col in worksheet.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = col[0].column_letter
            worksheet.column_dimensions[col_letter].width = max(max_len + 3, 10)
            
        # Format headers
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
        header_font = Font(name='Segoe UI', size=11, bold=True, color='FFFFFF')
        header_fill = PatternFill(start_color='1F4E78', end_color='1F4E78', fill_type='solid') # Slate Blue
        center_align = Alignment(horizontal='center', vertical='center')
        left_align = Alignment(horizontal='left', vertical='center')
        
        thin_border = Border(
            left=Side(style='thin', color='D9D9D9'),
            right=Side(style='thin', color='D9D9D9'),
            top=Side(style='thin', color='D9D9D9'),
            bottom=Side(style='thin', color='D9D9D9')
        )
        
        for cell in worksheet[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = center_align
            
        # Format cells
        cell_font = Font(name='Segoe UI', size=10)
        calculated_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid') # Soft Green for calculated
        
        for row_idx, row in enumerate(worksheet.iter_rows(min_row=2, max_row=worksheet.max_row), start=2):
            is_calculated = row[6].value == "No" # Is Total Labeled == No
            for col_idx, cell in enumerate(row):
                cell.font = cell_font
                cell.border = thin_border
                
                # Alignments
                if col_idx in [0, 3, 6, 7, 8]: # Page, Type, Is Total Labeled, Labeled, Calculated
                    cell.alignment = center_align
                else:
                    cell.alignment = left_align
                    
                # Highlight calculated rows
                if is_calculated:
                    cell.fill = calculated_fill

    print(f"Data successfully exported and styled in Excel at: {output_path}")
    return df
