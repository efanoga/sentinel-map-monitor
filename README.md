# Sentinel MAP Seller-Based Scanner

This version groups MAP violations by seller/domain. A scan may find many violating product listings, but the workflow creates one case per seller with all violating SKUs attached inside the case.

## Run

```bash
pip install -r requirements.txt
pip install python-dotenv
python -m uvicorn app.main:app --reload
```

Create a `.env` file next to `requirements.txt`:

```text
SERPER_API_KEY=your_key_here
```

Open http://127.0.0.1:8000
