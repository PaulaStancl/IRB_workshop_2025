# Author: Paula Breyer
# Project: IRB winter hackathon 2026 - "Santa's cookie crisis" | Created: 2026-12-03
#
# =============================================================================
#  SANTA'S COOKIE CRISIS: THE METABOLIC MYSTERY OF THE NORTH POLE
# =============================================================================
#
#  After centuries of cookies and milk, Santa feels tired, is always thirsty and
#  his weight keeps changing. The North Pole medical team collected clinical and
#  lifestyle data from 3836 adults (NHANES, USA). Your missions:
#
#   Part 0  Exploratory data analysis  - get to know the data
#   Part 1  Feature selection          - which variables do we really need?
#   Part 2  Supervised learning        - train >= 3 classifiers for Diabetes,
#                                        compare them, predict the hidden patients
#
#  THE COMPETITION
#   You get two data sets:
#     nhanes_santa_train.rds  3069 patients WITH their diabetes status
#     nhanes_santa_test.rds    768 patients WITHOUT diabetes status - one of
#                              them is Santa (PatientID "SANTA")!
#   Predict all 768 hidden patients and hand in submission_<team>.csv (see 2.6).
#   Scoring:  1. AUC on the hidden patients (your prob_Yes)   -> ranking
#             2. Is Santa diagnosed correctly? (your pred_class) -> tie-breaker
#
#  Team name: ......................
#  Members:   ......................
#
#  HOW TO USE THIS TEMPLATE
#   - Put this script, nhanes_santa_train.rds and nhanes_santa_test.rds in the same
#     folder and set it as working directory (Session > Set Working Directory).
#   - Every "TODO" is yours to fill in. Hints are given as comments.
#   - The code that is already written is plumbing - you may change it.
#   - Under every "ANSWER:" write 1-3 sentences interpreting your result.
#   - You choose the methods: everything from the course is allowed (and more).
#
#  VARIABLES
#   Diabetes      outcome: No / Yes
#   Age           years (top-coded at 80)
#   Sex           female / male
#   Race          Black / Hispanic / Mexican / White / Other
#   Education     8th Grade < 9-11th Grade < High School < Some College < College Grad
#   Poverty       family income / poverty threshold (0-5, 5 = 5 or more)
#   BMI           body mass index (kg/m2)
#   Pulse         resting heart rate (beats/min)
#   SystolicBP    systolic blood pressure (mmHg)
#   DiastolicBP   diastolic blood pressure (mmHg)
#   TotalCholesterol  total cholesterol (mmol/L)
#   HDLCholesterol    HDL ("good") cholesterol (mmol/L)
#   SleepHours    usual hours of sleep per night
#   SleepTrouble  ever told a doctor about trouble sleeping: No / Yes
#   PhysActive    does moderate/vigorous sport or recreation: No / Yes
#   Smoking       Never / Former / Current
# =============================================================================



# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
vec_pkgs <- c("data.table", "ggplot2", "ggpubr", "corrplot", "caret",
              "MASS", "Boruta", "pROC", "randomForest", "kernlab")

# install.packages(vec_pkgs)   # run once if something is missing
invisible(lapply(vec_pkgs, library, character.only = TRUE))

# Console as wide as the terminal (falls back to 80 when there is no terminal, e.g. batch Rscript)
options(width = max(80, suppressWarnings(as.numeric(system("tput cols", intern = TRUE, ignore.stderr = TRUE)))[1], na.rm = TRUE))

# Set seed for reproducibility (keep it!)
set.seed(2026)

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
# .rds files keep the factor levels ("Yes" is the 2nd level of Diabetes, and the
# hidden test set has the same levels, so predict() works on it directly)
nhanes      <- readRDS("nhanes_santa_train.rds")   # with Diabetes: use for everything
hidden_test <- readRDS("nhanes_santa_test.rds")    # no Diabetes: only for 2.6, Santa and the bonus


# =============================================================================
# PART 0 - EXPLORATORY DATA ANALYSIS
# =============================================================================

# 0.1 Get to know your data ---------------------------------------------------
# TODO: dimensions, first rows, structure and summary of the data.
# Hint: dim(nhanes); head(nhanes); str(nhanes); summary(nhanes)



# 0.2 How many participants have diabetes? ------------------------------------
# TODO: count and percentage of Diabetes No / Yes.


# ANSWER: Why does this proportion matter when you judge a model by accuracy?


# 0.3 Descriptive statistics by diabetes status -------------------------------
# TODO: mean or median of all numeric variables, separately for No / Yes.

# ANSWER: Which variables look different between the two groups?


# 0.4 Distributions and normality check ---------------------------------------
# TODO: choose ONE numeric variable (e.g. Age) and check if it is normally
#       distributed in people with and without diabetes.


# ANSWER: Is it normally distributed? Which test will you use in next task (0.5)?


# 0.5 Compare numeric variables between groups --------------------------------
#
#   WHICH TEST TO USE?
#   ---------------------------------------------------------------------------
#   Compare a NUMERIC variable between groups:
#     2 groups (e.g. Diabetes No/Yes)
#       - roughly normal         -> t-test             t.test(Age ~ Diabetes, data = nhanes)
#       - skewed / outliers      -> Wilcoxon test      wilcox.test(Age ~ Diabetes, data = nhanes)
#     > 2 groups (e.g. Smoking, Race, Education)
#       - roughly normal         -> ANOVA              summary(aov(BMI ~ Smoking, data = nhanes))
#       - skewed / outliers      -> Kruskal-Wallis     kruskal.test(BMI ~ Smoking, data = nhanes)
#   Compare a CATEGORICAL variable between groups:
#                                -> Chi-squared test   chisq.test(table(nhanes$Smoking, nhanes$Diabetes))
#   Relationship between two NUMERIC variables:
#       - roughly normal         -> Pearson            cor.test(nhanes$Age, nhanes$SystolicBP)
#       - skewed / outliers      -> Spearman           cor.test(..., method = "spearman")
#   ---------------------------------------------------------------------------
#
# TODO: Is your variable from 0.4 (e.g. Age) different between people with and
#       without diabetes? Choose the right test and show it on a boxplot.


# ANSWER: Which test did you choose and why? Is the difference significant?
#         Is it also large enough to matter?


# 0.6 Categorical variables and diabetes --------------------------------------
# TODO: choose ONE categorical variable (e.g. PhysActive) - is diabetes more
#       common in one of its groups?


# ANSWER:


# 0.7 Correlations ------------------------------------------------------------
# TODO: correlation matrix of the numeric variables.
# Hint: cor_data   <- ______________ # subset all numeric columns
#       cor_matrix <- cor(_____________, method = "________")
#       # Visualize the reuslts. What is the function to do that?

# ANSWER: Which variables are correlated? Could that matter later?


# =============================================================================
# PART 1 - FEATURE SELECTION
# =============================================================================
# Which variables do we really need to predict diabetes?
# Rule: feature selection uses ONLY the training data. The test set must stay
#       independent, otherwise your test result is too optimistic.

# 1.1 Train / test split ------------------------------------------------------
# Your own test set (from the labelled data), to check your models before you
# predict the hidden patients. Stratified: same proportion of diabetes in both.
trainIndex <- createDataPartition(nhanes$Diabetes, p = __________, list = FALSE)
trainData  <- nhanes[trainIndex]
testData   <- nhanes[-trainIndex]


# 1.2 Stepwise selection (AIC) ------------------------------------------------
# TODO: fit a logistic regression with ALL variables on trainData, then let
#       stepAIC() remove the variables that do not improve the model.
#       (Lower AIC = better balance between fit and number of variables.)
# Hint: full_model <- glm(Diabetes ~ ., data = trainData, family = binomial)
#       summary(full_model)
#       step_model <- stepAIC(full_model, direction = "________", trace = FALSE)
#       selected_vars <- attr(terms(step_model), "term.labels")
#       selected_vars

# ANSWER: Which variables were kept and which were removed? Does that agree
#         with what you found in Part 0?


# 1.3 BONUS: Boruta (random forest based selection) ---------------------------
# Hint: model_boruta <- Boruta(Diabetes ~ ., data = trainData)   # takes 1-2 min
#       print(model_boruta)
#       plot(model_boruta)
#       final_boruta <- getSelectedAttributes(TentativeRoughFix(model_boruta))
#       final_boruta

# ANSWER: Do stepAIC and Boruta select the same variables? Why could they differ?


# =============================================================================
# PART 2 - SUPERVISED LEARNING: PREDICT DIABETES
# =============================================================================

# 2.1 Cross-validation setup --------------------------------------------------
# Same folds for every model, so the comparison in 2.3 is fair.
# Diabetes is rare, so accuracy is misleading: we use ROC (AUC) as the metric.
cvIndex <- createFolds(trainData$Diabetes, k = ________, returnTrain = TRUE)
fitControl <- trainControl(method = _______,
                           number = ______,
                           index = cvIndex,
                           classProbs = TRUE,
                           summaryFunction = twoClassSummary)

# Careful: in caret's results "Sens" and "Spec" refer to the FIRST level of
# Diabetes ("No"). So caret's Spec = how many diabetics are detected.
# confusionMatrix(..., positive = "Yes") in 2.4 reports it the intuitive way.


# 2.2 Train at least THREE models ---------------------------------------------
# TODO: train >= 3 different models with train(). At least ONE of them uses
#       only the variables selected in Part 1.
# Ideas: "glm" (logistic regression), "rf" (random forest), "knn",
#        "svmRadial" (SVM), "rpart" (decision tree)
# Remember: knn and svm need preProcess = c("center", "scale").
# Example:
#   glm_model <- train(Diabetes ~ .,
#                      data = trainData,
#                      method = "glm",
#                      family = "binomial",
#                      metric = "ROC",
#                      trControl = fitControl)
#   glm_model
#
#   Only the selected variables:
#   data = trainData[, c("Diabetes", selected_vars), with = FALSE]
# Note: the variables were selected on the whole trainData, so the CV result of
#       this model is a bit too optimistic. Your test set (2.4) stays honest.



# 2.3 Compare cross-validation performance ------------------------------------
# TODO: compare your models.
# Hint: models <- list(model1 = glm_model, model2 = _____, model3 = _____)
#       cv_results <- resamples(models)
#       summary(cv_results)
#       bwplot(cv_results, metric = "ROC")

# ANSWER: Which model is best? Is the difference meaningful? Does the model
#         with fewer variables perform worse?


# 2.4 Evaluate on the test set ------------------------------------------------
# TODO: confusion matrix and ROC curve of your best model on the test set.
# Hint: predictions <- predict(glm_model, testData)
#       confusionMatrix(predictions, testData$Diabetes, positive = "Yes")
#
#       test_probs <- predict(glm_model, testData, type = "prob")[, "Yes"]
#       roc_test   <- roc(testData$Diabetes, test_probs, levels = c("No", "Yes"), direction = "<")
#       plot(roc_test, col = "blue", lwd = 2, main = "ROC Curve - Test dataset")
#       auc(roc_test)
# Bonus: the default cut-off is 0.5. Is a lower cut-off better for screening?
#        coords(roc_test, "best", ret = c("threshold", "sensitivity", "specificity"))

# ANSWER: How many diabetics does your model miss?


# 2.5 Important predictive features -------------------------------------------
# TODO: which features matter most? Compare at least two models.
# Hint: varImp(glm_model)
#       plot(varImp(rf_model), top = 10)

# ANSWER: Do the important features agree with Part 0 and Part 1?


# 2.6 Predict the hidden patients and submit ----------------------------------
# TODO: choose your final model and the cut-off for your Yes/No diagnosis
#       (0.5 by default - see the bonus in 2.4), then save your submission.
best_model <- NULL   # TODO, e.g. glm_model
cutoff     <- 0.5    # TODO: your cut-off

# hidden_probs <- predict(best_model, hidden_test, type = "prob")[, "Yes"]
# submission <- data.table(PatientID  = hidden_test$PatientID,
#                          prob_Yes   = hidden_probs,
#                          pred_class = ifelse(hidden_probs >= cutoff, "Yes", "No"))
# table(submission$pred_class)
# fwrite(submission, "submission_TEAMNAME.csv")   # <- put your team name here

# ANSWER: Which model and cut-off did you choose and why?


# =============================================================================
# FINAL MISSION - DOES SANTA HAVE DIABETES?
# =============================================================================
santa <- hidden_test[PatientID == "SANTA"]
santa

# TODO: look at Santa's values - how does he compare with the other patients?
#       What do your models say? Do they agree?
# Hint: submission[PatientID == "SANTA"]
#       predict(glm_model, santa, type = "prob")
#       predict(rf_model,  santa, type = "prob")

# ANSWER: Your diagnosis for Santa, how confident you are, and what you would
#         recommend the North Pole medical team to do next.


# =============================================================================
# BONUS - WHERE DO THE HIDDEN PATIENTS (AND SANTA) LIE?
# =============================================================================
# TODO: PCA of the training patients TOGETHER with the hidden patients, using
#       the variables of your best model (or all variables). Colour the points
#       by group and mark Santa.
# Hint: pca_vars <- selected_vars     # or all: setdiff(names(trainData), "Diabetes")
#       both     <- rbind(trainData[, ..pca_vars], hidden_test[, ..pca_vars])
#       group    <- c(paste("Train:", trainData$Diabetes),
#                     paste("Hidden: predicted", submission$pred_class))
#       # model.matrix() turns factors into 0/1 columns, so the PCA can use them
#       pca_input  <- scale(model.matrix(~ ., data = both)[, -1])
#       pca_result <- prcomp(pca_input)
#       summary(pca_result)
#       pca_df <- data.frame(pca_result$x[, 1:2], group = group,
#                            PatientID = c(rep("", nrow(trainData)), hidden_test$PatientID))
#       ggplot(pca_df, aes(PC1, PC2, col = group)) +
#         geom_point(alpha = 0.4) +
#         geom_point(data = pca_df[pca_df$PatientID == "SANTA", ],
#                    col = "red", size = 6, shape = 8) +
#         theme_minimal()

# ANSWER: Do the hidden patients look like the training patients? Do the
#         predicted "Yes" patients lie close to the training diabetics?
#         Where is Santa?
