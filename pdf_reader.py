from pypdf import PdfReader

pdf_path = "sample.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("PDF Reading Successful!")
print("------------------------")
print(text)

with open("extracted_text.txt", "w", encoding="utf-8") as file:
    file.write(text)

print("\nText saved successfully!")