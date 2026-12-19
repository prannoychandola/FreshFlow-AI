# Data attribution and lineage

- **Original dataset:** Dingdong Inc., FreshRetailNet-50K, version 1.0.
- **Dataset URL:** https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
- **Pinned revision:** 08c1fab7f9257bc73679d415d65d644165d351d4
- **Paper:** Wang et al., *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail*, arXiv:2505.16319; https://arxiv.org/abs/2505.16319
- **Source data license:** Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/
- **Changes:** deterministic training-key sample, open-hour aggregation, derived stockout counts, estimated demand, lagged features, predictions and benchmark reports. Raw files are downloaded separately from the pinned source. Snapshot artifacts are provided with this attribution.
- **Interpretation:** encoded identifiers are anonymized; normalized sales quantities do not represent known physical item quantities or currency. No attempt has been made to identify stores or customers. Derived estimates and models are from this research prototype, not endorsed by Dingdong Inc.

V2 uses a disjoint 1,200-series evaluation cohort, 3,600 development series, and derived forecast/history artifacts. The included local-pilot format example is a 97-day hourly extract for normalized store 0/product 129, renamed NORMALIZED_EXAMPLE, drawn from the prior development data. This illustrative extract retains the same CC BY 4.0 attribution and is not a retailer-specific trial.
