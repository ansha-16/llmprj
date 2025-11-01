!pip install PyPDF2 transformers torch
import PyPDF2
from transformers import pipeline
from google.colab import files
uploaded = files.upload()   # Upload your research paper PDF
pdf_path = list(uploaded.keys())[0]  # Get the uploaded filename
print(f"Uploaded file: {pdf_path}")
def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + " "
    return text

pdf_text = extract_text_from_pdf(pdf_path)
print("✅ PDF text extracted successfully! Sample:\n")
print(pdf_text[:1000])  # Show first 1000 characters
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
# Because transformers have a token limit, we’ll break text into chunks
def summarize_text(text, max_chunk=1000):
    chunks = []
    current_chunk = ""
    for sentence in text.split(". "):
        if len(current_chunk) + len(sentence) <= max_chunk:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk)
            current_chunk = sentence + ". "
    chunks.append(current_chunk)

    # Summarize each chunk
    summary = ""
    for chunk in chunks:
        result = summarizer(chunk, max_length=150, min_length=50, do_sample=False)
        summary += result[0]['summary_text'] + " "

    return summary

summary = summarize_text(pdf_text)
print("✅ Final Research Paper Summary:\n")
print(summary)

