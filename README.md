# Can AI Policy Correct the "Green Illusion" in Capital Markets?

### Greenwashing, Equity Mispricing, and Spatial Spillovers from China's AI Pilot Zones

**Author:** Haoyang Zhang (haoyz30@uci.edu)
**Affiliation:** University of California, Irvine
**Status:** Working paper — last updated April 2026

---

## Research Question

Do AI-related policy interventions improve information transparency in capital markets, suppress corporate greenwashing, and **causally correct equity mispricing** that arises from exaggerated environmental narratives ("green illusion")?

This paper exploits the **staggered rollout of China's National AI Pilot Zones** (initiated 2018, expanded through 2021–2022) as a quasi-experiment. Treatment cities receive policy bundles that improve regulatory monitoring, computational capacity, and disclosure-quality enforcement — channels through which AI deployment can detect greenwashing in real time.

---

## Headline Results (Chinese A-share panel, 2016–2024)

| Finding | Estimate | Method |
|---------|----------|--------|
| Sample size | 33,904 firm-year observations, 5,067 firms | CSMAR + WIND + manual collection |
| Greenwashing index reduction | −6.87 (p = 0.029) | Staggered DID, two-way FE |
| Effect size on equity mispricing | 0.12σ tightening | RKV decomposition + DID |
| State-owned enterprises | 1.4× larger effect | Heterogeneous DID |
| Spatial spillovers (direct) | +ve, p < 0.05 | Spatial Durbin model |
| Survives parallel-trend test | ✓ | Event-study leads/lags |
| Robust to alternative greenwashing measures | ✓ | Hua Zheng ESG E-pillar substitution |
| Holds after dropping COVID period | ✓ | Sub-sample re-estimation |

The result also replicates under (i) Callaway-Sant'Anna heterogeneous DID, (ii) Double Machine Learning, and (iii) PSM-DID matching.

---

## Methodology

### 1. Greenwashing Index Construction (FinBERT / MacBERT)

The core innovation is a **firm-year-level "Talk-Walk Gap" measure** built from annual report text:

**Step 1 — Sentence classification.** Fine-tune **MacBERT** (the Chinese-language BERT successor) on a labeled corpus of ~5,000 environmental sentences from prior literature, classifying each sentence in the MD&A section as:
- **Substantive**: contains specific actions, quantified investments, verifiable outcomes
- **Symbolic**: vague principles, aspirational language, unverifiable rhetoric

**Step 2 — Talk score.** For each firm-year, compute:
$$\text{Green Talk}_{i,t} = \frac{\#\,\text{Symbolic sentences}}{\#\,\text{Symbolic} + \#\,\text{Substantive sentences}}$$

**Step 3 — Walk score.** Use the Hua Zheng ESG **E-pillar** score (Chinese third-party environmental rating) as the "actual environmental performance" proxy. (Robustness: substitute three-waste emissions data.)

**Step 4 — Greenwashing index (GW).** Following the international literature (e.g., Yu, Luu & Chen 2020):
$$\text{GW}_{i,t} = \text{Percentile}(\text{Green Talk}_{i,t}) - \text{Percentile}(\text{Green Walk}_{i,t})$$

A high GW means the firm "talks green" much more than it "walks green" — the textbook definition of greenwashing.

### 2. Causal Identification — Staggered DID

China's AI Pilot Zone policy was rolled out in waves (Beijing-Shanghai 2018; Hangzhou-Tianjin-Shenzhen-Hefei-Chongqing-Suzhou 2019; Xi'an-Jinan-Chengdu-Guangzhou-Wuhan-Changsha-Qingdao 2020; further expansion 2021–22).

Baseline two-way fixed-effects DID:
$$Y_{i,t} = \alpha_i + \gamma_t + \beta \cdot \text{AI}_{c(i),t} + \delta \cdot X_{i,t} + \varepsilon_{i,t}$$

where $\text{AI}_{c(i),t} = 1$ if firm $i$'s headquartered city $c$ is a designated AI pilot zone in year $t$.

**Heterogeneous treatment effects** are estimated via **Callaway & Sant'Anna (2021)** to address the well-known bias of staggered TWFE under treatment-effect heterogeneity.

### 3. Equity Mispricing — RKV Decomposition

Following Rhodes-Kropf, Robinson & Viswanathan (2005), decompose firm market-to-book into:
$$\log(M/B)_{i,t} = \underbrace{\log(M/V)_{i,t}}_{\text{firm-specific mispricing}} + \underbrace{\log(V/B)_{i,t}}_{\text{long-run growth}}$$

where $V$ is the cross-sectional regression-implied "fair value." The first component is the mispricing measure used as a downstream outcome of the AI policy treatment.

### 4. Spatial Spillovers — Spatial Durbin Model

Test whether AI pilot designation in one province spills over to neighboring provinces' greenwashing through:
$$Y_{i,t} = \rho W Y + \beta \text{AI}_{i,t} + \theta W \text{AI}_{i,t} + \delta X + W X \mu + \alpha_i + \gamma_t + \varepsilon$$

Three weight matrices are tested: (i) inverse geographic distance, (ii) economic distance, (iii) first-order contiguity. Direct/indirect/total effects are decomposed via LeSage & Pace (2009).

### 5. Double Machine Learning Robustness

Apply **DML** (Chernozhukov et al. 2018) with random forests as nuisance learners to non-parametrically control for the high-dimensional vector of firm and city-level covariates, providing a model-free check on the DID coefficient.

---

## Repository Structure

```
green-illusion-finbert/
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── 01_text_extraction.py          # MD&A section extraction from annual reports
│   ├── 02_macbert_finetune.py         # Fine-tune MacBERT for substantive vs symbolic
│   ├── 03_construct_gw_index.py       # Talk × Walk → firm-year GW index
│   ├── 04_panel_construction.py       # Merge GW + financials + city-level treatment
│   ├── 05_baseline_did.py             # Two-way FE DID baseline
│   ├── 06_callaway_santanna.py        # Heterogeneous-treatment-effects DID
│   ├── 07_event_study.py              # Parallel-trend test
│   ├── 08_rkv_mispricing.py           # RKV decomposition + DID on mispricing
│   ├── 09_spatial_durbin.py           # Spatial spillovers
│   ├── 10_dml_robustness.py           # Double ML
│   ├── 11_heterogeneity.py            # SOE vs non-SOE; size; pollution intensity
│   └── 12_psm_did.py                  # Propensity-score-matched DID
├── data/
│   └── README.md                      # Data sources
├── results/
│   ├── tables/
│   └── figures/
└── paper/
    └── working_paper.pdf              # Manuscript on request
```

---

## Data Sources

| Source | What we use | Access |
|--------|-------------|--------|
| **CSMAR** (China Stock Market & Accounting Research) | Firm financials, ownership, governance, annual report PDFs | Subscription (UCI library) |
| **WIND** | A-share daily prices, ESG ratings | Subscription |
| **Hua Zheng ESG** | Environmental pillar score (Walk proxy) | Subscription |
| **Chinese MIIT** | AI Pilot Zone designations and dates | Public |
| **Chinese Patent Office** | Green / AI patent applications | Public, scraped |
| **National Bureau of Statistics** | City-level GDP, industrial structure, pollution emissions | Public |

**Sample**: 33,904 firm-year observations, 5,067 unique firms, 30 provinces, 2016–2024.

---

## Reproducibility

```bash
git clone https://github.com/<username>/green-illusion-finbert.git
cd green-illusion-finbert
pip install -r requirements.txt

# Step 1 (slow, GPU recommended): MacBERT fine-tuning
python code/02_macbert_finetune.py     # ~3 hours on A100

# Step 2-12: empirical pipeline
python code/03_construct_gw_index.py
python code/04_panel_construction.py
python code/05_baseline_did.py
# … etc.
```

Pre-computed GW index (firm-year level) is available on request to reduce the GPU compute burden.

---

## Key References

- Callaway, B., & Sant'Anna, P. (2021). Difference-in-differences with multiple time periods. *J. Econometrics*, 225(2), 200–230.
- Chernozhukov, V., et al. (2018). Double/debiased machine learning. *Econometrics J.*, 21(1), C1–C68.
- Cui, Y., Devlin, J., Chang, M., et al. (2020). Pre-Training with Whole Word Masking for Chinese BERT. *IEEE/ACM Trans. Audio Speech Lang. Process*, 29, 3504–3514. (MacBERT)
- LeSage, J., & Pace, R. K. (2009). *Introduction to Spatial Econometrics*. CRC Press.
- Rhodes-Kropf, M., Robinson, D. T., & Viswanathan, S. (2005). Valuation waves and merger activity: The empirical evidence. *J. Financial Economics*, 77(3), 561–603.
- Yu, E. P., Luu, B. V., & Chen, C. H. (2020). Greenwashing in environmental, social and governance disclosures. *Research in International Business and Finance*, 52, 101192.

---

## Contact

For data access, full code, or paper draft: **haoyz30@uci.edu**

License: MIT (code). Data subject to provider terms.
