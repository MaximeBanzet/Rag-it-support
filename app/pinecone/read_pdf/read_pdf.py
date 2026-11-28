import pymupdf

def read_pdf(path: str) -> str: 
    """
    Reads the text content from a PDF file.

    Args:
        path (str): The file path to the PDF document.

    Returns:
        str: The extracted text from the PDF.
    """

    text = ""
    with pymupdf.open(path) as pdf:
        for page in pdf:
            text += page.get_text() + "\n"

    return text