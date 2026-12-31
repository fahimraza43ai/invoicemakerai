# Invoice Studio AI

A conversational invoice drafting app built with Streamlit by Fahim Raza. The LLM translates text into structured invoice edits; Python validates line items and calculates all financial totals using decimal arithmetic. No LLM-generated total is trusted.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

For natural-language local AI, install Ollama, run it, and pull `qwen2.5:1.5b`. The app also supports an offline structured command mode and manual editor, so recruiters can try a demo without a model.

Example offline command:

```
Customer: Ali Traders; Item: Website design | 1 | 45000; Currency: PKR
Discount: 5%; Tax: 0%; Terms: Payment within 15 days
```

## Deploy on Streamlit Community Cloud

Upload this folder's contents to GitHub and select app.py on https://share.streamlit.io/. Set Python 3.12 and add the following in Streamlit Secrets (never commit the real key):

```toml
INVOICE_PROVIDER = "Groq"
GROQ_API_KEY = "YOUR_KEY"
GROQ_MODEL = "openai/gpt-oss-120b"
```

Groq is hosted open-weight inference; account quotas and pricing may apply. Configure provider-side usage limitations for a public demo. Local Ollama is not available automatically on Streamlit Cloud.

## Features
- Chat-based extraction and editing with validated atomic operations.
- Company profile, logo, brand color, customer details, invoice dates, payment details.
- Manual line-item editing, percentage or fixed discount and user-entered tax.
- Decimal totals: each line rounded to 2 decimal places, discount applied before tax, tax rounded to 2 decimals.
- Undo, new invoice, PDF export, editable JSON draft export and restoration.
- Sample data and local structured commands.

## Scope and privacy

This is a portfolio prototype, not a production accounting system. Drafts and company profiles are session-local, not saved across sessions unless exported. No authentication, multi-tenant database, invoice numbering ledger, payment processing, or statutory e-invoicing integration. Review the invoice and applicable tax requirements before issuing. PDF built-in fonts support Latin text; Urdu script/non-Latin glyphs may be replaced, while Roman Urdu is supported in chat. Hosted AI receives the chat request and current invoice draft, so only use authorized/non-confidential information. Model responses may be incorrect; review every update.

## Tests
```bash
python -m pip install pypdf
python -m unittest discover -s tests -v
```
