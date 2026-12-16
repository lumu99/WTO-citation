# External precedent-treatment data

This directory contains a fixed public release of the NLLP239 precedent-treatment dataset for a limited cross-domain diagnostic.

- `SOURCE_hf.csv` is the source dataset snapshot.
- `nllp239_manifest_v1.json` records the source revision, license metadata, checksum, and file dimensions.
- `nllp239_crosswalk_A_review_v1.csv` records the reviewed mapping of source labels to the project's narrower comparison categories.

Source dataset: [Hugging Face dataset page](https://huggingface.co/datasets/mmikaildemir/negative_treatment). The archived file uses revision `bb98dee1ae63fe6f3991a616074b943bf4865e0e`. The source page identifies the dataset release as MIT-licensed. The upstream legal texts may have separate rights and terms.

Reference: M. Mikail Demir and M. Abdullah Canbaz. 2025. “Validate Your Authority: Benchmarking LLMs on Multi-Label Precedent Treatment Classification.” NLLP 2025, 172–183. DOI: 10.18653/v1/2025.nllp-1.13.

The source dataset contains 239 rows and six columns. Its label taxonomy differs from the WTO task. This is a limited diagnostic and does not provide a complete five-class external evaluation.
