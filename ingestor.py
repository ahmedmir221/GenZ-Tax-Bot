from langchain_community.document_loaders import PyMuPDFLoader

# 1. Target your exact FBR files
file_1 = "IncomeTaxOrdinance,2001.pdf"
file_2 = "FInanceAct2025.pdf"

print("Starting the PDF extraction... this might take a few seconds.")

# 2. Read the Income Tax Ordinance
print(f"\nReading {file_1}...")
loader_ordinance = PyMuPDFLoader(file_1)
docs_ordinance = loader_ordinance.load()
print(f"✅ Massive W! Read {len(docs_ordinance)} pages from the Ordinance.")

# 3. Read the Finance Act
print(f"\nReading {file_2}...")
loader_finance = PyMuPDFLoader(file_2)
docs_finance = loader_finance.load()
print(f"✅ Massive W! Read {len(docs_finance)} pages from the Finance Act.")

# 4. Prove it worked by printing the first 300 characters
print("\n--- Vibe Check: First 300 characters of the Ordinance ---")
print(docs_ordinance[0].page_content[:300])