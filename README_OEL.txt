MACHINE LEARNING LAB OEL — STEEL PLANT ELECTRICITY DEMAND

FILES
- solution.py: complete end-to-end Python solution
- Steel_industry_data.csv: the dataset supplied with the assignment

HOW TO RUN (VS CODE / TERMINAL)
1. Put solution.py and Steel_industry_data.csv in the same folder.
2. Install the libraries:
       pip install pandas numpy matplotlib scikit-learn
3. Open a terminal in that folder and run:
       python solution.py
4. Enter your OWN complete registration number when prompted.
5. The script creates an OEL_outputs folder containing:
       solution.py
       cleaned_data.csv
       individual_predictions.csv
       results.json
       plots/ (8 PNG plots)
6. Rename OEL_outputs to your required submission folder name:
       RegNo_Name
   For example: YOURREGNO_yourname

GOOGLE COLAB
1. Upload solution.py and Steel_industry_data.csv to the same Colab session folder.
2. Run:
       !pip install pandas numpy matplotlib scikit-learn
       !python solution.py
3. Enter your actual registration number when prompted.
4. Download the generated OEL_outputs folder and rename it to RegNo_Name.

IMPORTANT ASSIGNMENT DECISIONS
- interval_id is assigned from the original CSV row order before cleaning.
- The dataset's daily 00:00 row is placed after 23:45 but retains the same date label.
  Therefore the script preserves original row order instead of sorting by parsed date.
- The personal set is interval_id % 2500 == D. It is removed before the chronological
  70% train / 15% validation / 15% test split and is never used to fit/tune models.
- Regression target: Usage_kWh.
- Classification target: Maximum_Load = 1; Light_Load and Medium_Load = 0.
- CO2(tCO2), Usage_kWh as a classification input, Load_Type as a regression input,
  and interval_id are excluded from model predictors to avoid leakage/non-operational inputs.
- Numeric features are imputed and standardized; WeekStatus and Day_of_week are
  imputed and one-hot encoded. The scaler/encoder are fitted on training data only.
- IQR outliers are counted but retained because genuine electricity-demand peaks
  should not be deleted without evidence that they are errors.
- The assignment says missed peaks cost more than false alerts but gives no numeric
  cost ratio. The script uses a transparent 5:1 false-negative:false-positive cost
  assumption (FN_COST=5, FP_COST=1). You can change these values near the top of
  solution.py if your instructor specifies another ratio.
- SVM kernel is selected automatically: L even -> polynomial (degree 3), L odd -> RBF.
  C values 0.1, 1, and 10 are compared.
- The assigned threshold is calculated automatically as 0.30 + 0.05*L.
  The script also chooses an operating threshold on validation data.

WHAT TO REVIEW BEFORE WRITING THE SOLUTION SHEET
- results.json: the exact compact submission schema requested for the OEL, including
  registration number, row counts, split sizes, selected features, model names,
  assigned/selected thresholds, SVM kernel/C values, and Decision Tree depth values.
- Model metrics and detailed comparisons are printed in the terminal; the plots/
  folder contains the visual evidence for the Solution Sheet.
- plots/: all eight visualizations. Use at least four in the solution sheet.
- For regression, compare MAE, RMSE and R2 on validation and test data. Use the
  Decision Tree depth table to discuss overfitting.
- For Logistic Regression, report the confusion matrix, Accuracy, Precision, Recall,
  F1, Specificity and ROC-AUC at its validation-selected threshold.
- For SVM, explain that increasing C penalizes training errors more strongly and
  generally narrows the margin; decreasing C applies stronger regularization and
  generally allows a wider margin. Use actual metrics/support-vector counts from
  your run rather than assuming performance must improve with C.
- Compare Decision Tree feature importances with Linear/Logistic coefficient rankings.
- Personal-set recall/precision are based on only about 14 records, so interpret them
  cautiously; one missed peak can change recall substantially.

VIVA REMINDER
Be ready to explain data leakage, time-based splitting, why scaling is used for
linear/SVM models, the meaning of MAE/RMSE/R2, confusion-matrix terms, threshold
trade-offs, SVM kernel/C, and why personal test records are excluded from training.
