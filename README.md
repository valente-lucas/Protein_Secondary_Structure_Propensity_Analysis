# Protein Secondary Structure Propensity Analysis

## 1. Project Description

This project focuses on studying the relationship between the physicochemical properties of amino acids and the formation of protein secondary structures (Alpha-Helices and Beta-Sheets). The ultimate goal is to generate a new feature engineering approach—a binary encoding model—that can serve as an **algorithmic bias** input to significantly improve the performance and reduce the input dimensionality of neural networks in protein structure prediction tasks.

The methodology involves rigorous statistical testing to move beyond simple propensity scores, ensuring the identified correlations are statistically relevant.

### Key Objectives:

* **Establish Correlation:** Determine the statistically relevant correlation between amino acid occurrence (and their physicochemical characteristics) and the formation of specific secondary structures.
* **Segment Analysis:** Analyze amino acid distribution in two distinct ways: by general secondary structure type (Helix/Sheet/Coil) and by defined specific spatial positions flanking and within these structures.
* **Data Encoding:** Develop a binary encoding model for amino acids based on the qualitative physicochemical characteristics proven to be statistically relevant.

## 2. Solution Pipeline

The project follows a rigorous data-driven analysis pipeline:

1.  **Data Acquisition and Preparation:** Obtain a high-quality, non-redundant subset of protein chains from the Protein Data Bank (PDB) using the PISCES server. This dataset is restricted to chains resolved via X-ray crystallography, with specific resolution, length, and sequence identity criteria.
2.  **Secondary Structure Assignment:** Use structural data from CIF files to assign secondary structures (H for Helix, E for Sheet, C for Coil) to each residue, following the Pauling et al. (1951) standard.
3.  **Specific Position Mapping:** Define and map amino acids to specific structural positions (e.g., starts/ends, internal residues, flanking regions) as a preprocessing step for detailed propensity analysis.
4.  **Statistical Analysis:** Perform statistical hypothesis tests to compare the observed amino acid and physicochemical property distribution against the expected distribution in the overall dataset.
    * **Amino Acid Propensity:** Chi-Square Goodness-of-Fit test with Adjusted Residuals analysis.
    * **Quantitative Properties (Hydrophobicity, Isoelectric Point, Volume):** Mann-Whitney U test.
    * **Qualitative Properties (Polarity, Charge, Hydropathy):** Chi-Square test with Adjusted Residuals analysis.
5.  **Binary Encoding:** Create a 5-bit binary encoding scheme for the 20 canonical amino acids based on the statistically significant qualitative physicochemical properties. The same binary encoding logic is applied to the final SS3 and SS8 structural labels.

## 3. Technologies and Tools Used

This project utilizes the Python ecosystem for data processing, bioinformatics tasks, statistical analysis, and machine learning model preparation.

| Category | Tool/Library | Purpose |
| :--- | :--- | :--- |
| **Data Processing & Analysis** | `pandas`, `numpy` | Efficient data manipulation and numerical operations. |
| **Bioinformatics** | `BioPython` (`SeqIO`, `PDB.MMCIF2Dict`) | Reading FASTA and CIF files, sequence parsing, and extracting structural information for secondary structure assignment. |
| **Statistical Analysis** | `statsmodels.api`, `scipy.stats` | Implementation of Chi-Square, Mann-Whitney U tests, and Gaussian fittings for morphological analysis. |
| **Machine Learning** | `tensorflow.keras` | Building and training potential neural networks (as per the code's structure). |
