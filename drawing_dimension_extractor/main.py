import argparse
import os
import sys
from extractor import (
    extract_dimensions_vector,
    extract_dimensions_scanned,
    extract_dimensions_gemini,
    save_to_excel
)

def main():
    # Fix Windows console encoding for UTF-8 output (prevents issues with progress bars like EasyOCR)
    import io
    if sys.platform.startswith('win'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

    parser = argparse.ArgumentParser(
        description="2D Drawing Dimension Extractor - Extract dimensions and sum collinear segments from PDFs."
    )
    parser.add_argument(
        "--pdf", 
        required=True, 
        help="Path to the 2D drawing PDF file."
    )
    parser.add_argument(
        "--mode", 
        choices=["auto", "vector", "scanned", "gemini"], 
        default="auto",
        help="Extraction mode. 'auto' tries vector first, then local scanned OCR. 'gemini' uses the Google GenAI API."
    )
    parser.add_argument(
        "--output", 
        default="extracted_dimensions.xlsx", 
        help="Path to save the output Excel file."
    )
    parser.add_argument(
        "--api-key", 
        help="Google Gemini API Key (or set the GEMINI_API_KEY environment variable)."
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf):
        print(f"Error: PDF file '{args.pdf}' not found.")
        sys.exit(1)
        
    print(f"Starting extraction on: {args.pdf}")
    print(f"Selected Mode: {args.mode}")
    print(f"Output File: {args.output}")
    print("-" * 50)
    
    results = []
    
    # Mode routing
    if args.mode == "gemini":
        # Check API key
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("Error: Gemini mode requires an API key. Set the GEMINI_API_KEY environment variable or pass --api-key.")
            sys.exit(1)
        results = extract_dimensions_gemini(args.pdf, api_key=api_key)
        
    elif args.mode == "vector":
        results = extract_dimensions_vector(args.pdf)
        if not results or all(len(page['dimensions']) == 0 for page in results):
            print("Warning: Vector extraction returned no dimensions. PDF may be raster/scanned.")
            
    elif args.mode == "scanned":
        results = extract_dimensions_scanned(args.pdf)
        
    else: # auto mode
        print("Attempting vector extraction...")
        try:
            results = extract_dimensions_vector(args.pdf)
            # If no dimensions are found, try scanned mode
            flat_dims_count = sum(len(page.get('dimensions', [])) for page in results)
            if flat_dims_count == 0:
                print("No vector elements found. Falling back to local scanned OCR mode...")
                results = extract_dimensions_scanned(args.pdf)
        except Exception as e:
            print(f"Vector extraction failed: {e}. Falling back to local scanned OCR mode...")
            results = extract_dimensions_scanned(args.pdf)
            
    # Process results and save to Excel
    flat_dims = sum(len(page.get('dimensions', [])) for page in results)
    print("-" * 50)
    print(f"Extraction completed. Found {flat_dims} dimensions across {len(results)} pages.")
    
    if flat_dims > 0:
        # Display summary in console
        print("\nExtracted Dimensions Summary:")
        for page_data in results:
            print(f"\nPage {page_data.get('page')}: {page_data.get('part_name')} (DWG: {page_data.get('drawing_number')})")
            for idx, dim in enumerate(page_data.get('dimensions', []), start=1):
                label = dim.get('label', '')
                source = dim.get('source', 'labeled')
                val_type = dim.get('type', 'unknown')
                
                if dim.get('is_total_labeled'):
                    print(f"  {idx}. [{val_type.upper()}] {label}: {dim.get('calculated_total')} (Source: {source})")
                else:
                    print(f"  {idx}. \033[92m[{val_type.upper()}] {label}: {dim.get('calculated_total')} (CALCULATED)\033[0m")
                    
        # Save to Excel
        df = save_to_excel(results, args.output)
    else:
        print("No dimensions were extracted. Excel sheet was not created.")

if __name__ == "__main__":
    main()
