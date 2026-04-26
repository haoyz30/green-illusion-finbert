# Data Sources

## Firm-level (Chinese A-share)

| Variable | Source | Coverage |
|----------|--------|----------|
| Annual report PDFs (MD&A section) | CNINFO + manual collection | 2016–2024 |
| Financial statements | CSMAR (Wind backup) | 5,067 firms × 9 years = ~45K firm-years |
| Hua Zheng ESG E-pillar score | Hua Zheng (Sino-Securities) | 2018 onward |
| Stock prices, returns | CSMAR / Wind | Daily |
| Three-waste emissions | Firm CSR reports + CSMAR | Robustness only |

## City / Province level

| Variable | Source |
|----------|--------|
| AI Pilot Zone designation | Ministry of Industry & Information Technology (MIIT), public list |
| Green Finance Reform Pilot Zones | State Council, 2017 (used in interaction analysis) |
| GDP, industry shares, population | National Bureau of Statistics yearbooks |
| Province coordinates (centroids) | OpenStreetMap |

## Patents

- Green patents: WIPO IPC green inventory mapping
- AI patents: USPTO + CNIPA classification, scraped via PatSnap

## Labeled training corpus for MacBERT

~5,000 sentences hand-labeled following:
- Yu, Luu & Chen (2020) — Greenwashing in ESG disclosures
- Bingler, Kraus, Leippold & Webersinke (2022) — Cheap Talk and Cherry-Picking (climateBERT)
- Cojoianu et al. (2021) — Greenwashing detection via NLP

Augmented with active-learning rounds on uncertain MacBERT predictions.

## Sample summary

- 33,904 firm-year observations
- 5,067 firms
- 30 provinces (Tibet excluded due to data sparsity)
- Time period: 2016–2024
