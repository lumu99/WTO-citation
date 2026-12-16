# Data sources and acquisition

The corpus consists of English WTO Panel and Appellate Body reports in the trade-remedy fields ADA, SCM, and SA. `data/manifest.csv` is the document-level inventory. Its `url` field points to the official WTO report PDF, `file_name` identifies the packaged local copy, `sha256` supports integrity checks, and `included` distinguishes the 25 corpus reports from four excluded candidates.

The official WTO dispute-settlement case archive is the starting point for locating reports. Each report's direct PDF address is recorded in the manifest. The corresponding files are included under `data/raw/`, so the application and experiments do not need to fetch data at runtime. To verify a local copy, compare its SHA-256 with the manifest and check that the PDF title page's WT/DS document symbol matches `doc_id`, `ds_number`, and `doc_type`.

The files are public WTO dispute reports obtained from WTO's official domain. The manifest preserves their report identifiers, publication year, official source URL, local file path, and checksum. It also records excluded candidates for transparency.
