"""
Load and extract text from PDF files
"""

import os
import pdfplumber


def load_pdf_from_data_folder() -> str:
    """
    Load the ONLY PDF file from 'data' folder
    
    Returns:
        Full text extracted from PDF
        
    Raises:
        FileNotFoundError: If no PDF found in data folder
    """
    
    # Get list of files in data folder
    data_folder = "data"
    
    # Check if data folder exists
    if not os.path.exists(data_folder):
        raise FileNotFoundError("❌ 'data' folder not found! Create it and add a PDF.")
    
    # Find all PDF files in data folder
    pdf_files = [f for f in os.listdir(data_folder) if f.endswith('.pdf')]
    
    if not pdf_files:
        raise FileNotFoundError("❌ No PDF files found in 'data' folder!")
    
    if len(pdf_files) > 1:
        print(f"⚠️  Found {len(pdf_files)} PDFs. Using: {pdf_files[0]}")
    
    # Use the first PDF
    pdf_path = os.path.join(data_folder, pdf_files[0])
    print(f"📄 Loading PDF: {pdf_files[0]}")
    
    # Extract text from PDF
    full_text = ""
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            print(f"📖 PDF has {total_pages} pages")
            
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text:
                    full_text += text + "\n"
                print(f"   ✅ Extracted page {page_num}/{total_pages}")
    
    except Exception as e:
        raise Exception(f"❌ Error reading PDF: {str(e)}")
    
    if not full_text.strip():
        raise Exception("❌ PDF has no readable text!")
    
    print(f"✅ PDF loaded successfully! Total characters: {len(full_text)}")
    return full_text
