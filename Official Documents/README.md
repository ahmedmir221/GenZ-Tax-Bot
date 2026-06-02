# ⚠️ Official Tax Documents Required

**Important:** The TaxBro bot relies on Retrieval-Augmented Generation (RAG) to provide accurate answers. **It will not work properly without the official tax law documents!**

Because the official PDF documents from the Federal Board of Revenue (FBR) are very large (often >100MB), they are not included in this GitHub repository.

## How to make the bot work:

1. Create a folder named `Official Documents` in the root of your project if it doesn't already exist.
2. Download the relevant official PDF documents from the [FBR Website](https://fbr.gov.pk/).
3. Place the downloaded PDFs directly inside this `Official Documents` folder.

### Recommended Documents to Include:
- `IncomeTaxOrdinance,2001.pdf`
- `FInanceAct2025.pdf`
- `IncomeTaxRules2002AmendedUpto24.11.2023.pdf`
- `SalesTaxActupdatedupto2025-26.pdf`
- `Tariff-2025-26.pdf`
- `WHT-RateCard.pdf`
- Any relevant provincial sales tax acts (e.g., Sindh Sales Tax on Services Act).

### What happens next?
Once the PDFs are placed in this folder, simply start the FastAPI server:
```bash
uvicorn main:app --reload --port 8000
```
The bot's **Auto-Sync Engine** will automatically detect the new PDFs, chunk them, and build the `tax_db` Chroma vector database so you can start chatting!
