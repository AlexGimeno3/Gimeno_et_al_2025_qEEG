# An exploratory survey of quantitative EEG parameters’ association with two-year neurodevelopmental outcomes in infant cardiac surgery



## Description of the data and file structure

This repository contains the data and code used for the paper "An exploratory survey of quantitative EEG parameters’ association with two-year neurodevelopmental outcomes in infant cardiac surgery". In short, for this study, EEG recordings were obtained for infants undergoing cardiopulmonary bypass. The channel P3-P4 was extracted, and this signal underwent artifact rejection, filtering, and then quantitative EEG feature extraction for a wide range of spectral and amplitude features. For each signal, each feature was extracted every 30 seconds in windows of 60 seconds (except for rEEG features, which were extracted every 2 seconds). Since there were 82 parameters examined, each of the 19 patients had 82 time series associated to them. Then, for each time series for each patient, 5 summary statistics were calculated: median, IQR, Theil-Sen slope, RMSE around the Theil-Sen slope line of best fit, and Mann-Kendall τ (a measure of time series monotonicity). Therefore, each patient ultimately had 82\*5 = 410 variables generated for them.

Two years after the surgeries, children underwent neurodevelopmental testing with either the Bayley Scales of Infant and Toddler Development-III (Bayley-III) or Vineland Adaptive Behavior Scales, 3^rd^ Edition (VABS-III). Those patients with a composite score more than one standard deviation below the standardized mean on their test were included in the neurodevelopmental delay (ND) group. The other patients were included in the non-ND group.

The two groups were compared across all of the 410 variables using robust linear models, with intraoperative seizure and gestational age at recording being used as covariates. P-values were determined using a permutations-based approach. Finally, given the large number of comparisons and potentially collinearity of p-values, significance for each variable was determined using the local false-discovery rate, with 0.05 being the cutoff for a significant difference and 0.20 being the cutoff for a potentially interesting difference that may warrant future investigation.

### Files and variables

The repository has 3 main directories, each with various subdirectories. Note that all scripts were run in Python verson 3.12.7, with the dependencies described as below.

#### **Data**

This directory contains the data produced in this project.

The file *final\_data.sav* is an SPSS file containing all data (clinical, demographic, outcomes, and EEG) for the 19 patients included in the final analysis; the legend/key for the different variable codings can be found in the *Variables* tab. (NB: these same data, without metadata, can be found in *Statistics Code* directory, as *permutation\_glm.py* pulls from these data.) These data have been omitted from this version of the repository, as institutional approval to share these data publicly is pending.

The file *data\_supplement.pdf* contains a formatted PDF of the results of all analyses.

In the *Time Series* subdirectory, the time series for each parameter for each patient is stored. The file names are formatted as *timeseries\_\[feature]\_\[patient\_number].csv*. Each CSV file has two columns: the first denotes the values for that parameter in each window, while the second denotes the time (in hours) from the start of the time series. These data have been omitted from this version of the repository, as institutional approval to share these data publicly is pending.

## Code/software

#### Signal Processing Code

This directory contains all the code needed to replicate the signal processing steps of the project.

*analyze\_files.py* is the master script that can be run to execute the analysis. Note that this script should be run in a virtual environment with the dependencies from *signal\_processing\_requirements.txt* installed.

*nicolet\_files* is a folder demonstrating how Nicolet EDF files should be stored; note that these do not reflect real patient names or files and are for demonstrative purposes only.

The folder *patient\_data* contains two toy Excel sheets as well as its own README file. *nicolet\_file\_times.xlsx* demonstrates how EEG recording metadata was formatted for processing. *surgery\_time\_data.xlsx* documents how CPB times were formatted for processing. The *README.txt* provides more granular detail describing the contents of these Excel files.

The folder *processing\_run* contains the folder structure needed for appropriate caching throughout the pipeline.

The folder *processing\_scripts* contains the scripts used in each step of the EEG processing pipeline. *\_1\_nicolet\_stitching\_cutting.py*\*\*  and *\_1\_all\_file\_combiner.py*\*\* were the files used to combine the signals from disparate .edf files from the same patient into one continuous signal (stored in an *alex\_raw* or *alex\_raw\_efficient* object \[see *utils* folder]). *\_2\_artefact\_rejection.py* performed artefact rejection. *\_3\_preprocessing.py* performed filtering. *\_4\_extract\_variables.py* applied the functions stored in the scripts in the directory *4\_variable\_functions* onto the analyzed signals.

The folder *utils* contains various additional Python scripts needed to make the pipeline work. Note that the parameters used to process files in the current paper can be found in *processing\_parameters\_intraop.py*.

#### Statistics Code

This directory contains all the code needed to replicate the statistical analysis for this project. Note that scripts should be run in a virtual environment containing the dependencies listed in the *statistics\_requirements.txt* file.

*build\_pdf.py* is a script that uses the data in *analysis\_step\_1.csv* to build a more user-readable and -friendly data PDF (as well as a CSV file documenting the results: *analysis\_step\_2.csv*). This script also performs local FDR calculations from the p-values in *analysis\_step\_1.csv*.

*permutation\_glm.py* is the script that performs the robust linear modelling as well as the permutation analysis to determine p-values. It uses the data in *final\_data.xlsx* to do this, and creates the output *analysis\_step\_1.csv*. *final\_data.xlsx* has been omitted from this version of the repository, as institutional approval to share these data publicly is pending.

