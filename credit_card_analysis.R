# =============================================================
#  Credit Card Default Analysis System – R Script
#  B.Tech Data Science Final Project
#  RStudio Integration: EDA + Preprocessing + Model Comparison
# =============================================================
#
#  USAGE:
#    1. Open this file in RStudio
#    2. Set your working directory: setwd("path/to/your/project")
#    3. Place your dataset file in the working directory
#    4. Run the script section by section (or all at once)
#    5. Output: cleaned_credit_data.csv (for Power BI import)
# =============================================================

# ── 0. Install & Load Required Libraries ────────────────────
# Run this block only once to install packages
# install.packages(c("tidyverse", "ggplot2", "dplyr", "readxl",
#                    "corrplot", "gridExtra", "caret", "pROC",
#                    "scales", "viridis", "ggthemes"))

library(tidyverse)     # Core data science toolkit
library(ggplot2)       # Grammar of Graphics plotting
library(dplyr)         # Data manipulation
library(readxl)        # Read Excel files
library(corrplot)      # Correlation heatmap
library(gridExtra)     # Multi-panel plots
library(caret)         # ML framework (for logistic regression)
library(pROC)          # ROC curve analysis
library(scales)        # Axis formatting helpers
library(viridis)       # Color palettes
library(ggthemes)      # Professional ggplot themes

# Set a clean, consistent plot theme for all charts
theme_set(theme_minimal(base_size = 13) +
            theme(plot.title   = element_text(face = "bold", size = 14, hjust = 0.5),
                  plot.subtitle = element_text(color = "gray50", hjust = 0.5),
                  axis.title    = element_text(face = "bold"),
                  legend.position = "bottom"))

cat("✅ Libraries loaded successfully.\n")


# ═══════════════════════════════════════════════════════════════
# SECTION 1 – DATA LOADING
# ═══════════════════════════════════════════════════════════════

# ── 1.1 Load the Dataset ─────────────────────────────────────
# The UCI dataset is available as Excel (.xls/.xlsx) or CSV.
# Adjust the path/filename below to match your file.

DATA_FILE <- "credit.xls" ̥  # ← your dataset filename

# Detect file extension and load accordingly
if (grepl("\\.xls", DATA_FILE, ignore.case = TRUE)) {
  # Excel files often have a header row that needs skipping
  df_raw <- read_excel(DATA_FILE, skip = 1, col_names = TRUE)
  cat("✅ Loaded Excel file:", DATA_FILE, "\n")
} else {
  df_raw <- read.csv(DATA_FILE, stringsAsFactors = FALSE)
  cat("✅ Loaded CSV file:", DATA_FILE, "\n")
}

cat("── Raw dimensions:", nrow(df_raw), "rows ×", ncol(df_raw), "cols\n")
glimpse(df_raw)


# ── 1.2 Standardise Column Names ─────────────────────────────
# Rename to match the Python pipeline conventions exactly
df_raw <- df_raw %>%
  rename_with(toupper)   # uppercase all names first

# Rename the target column — handles both dot and space variants
if ("DEFAULT.PAYMENT.NEXT.MONTH" %in% names(df_raw)) {
  df_raw <- df_raw %>% rename(DEFAULT = `DEFAULT.PAYMENT.NEXT.MONTH`)
} else if ("DEFAULT PAYMENT NEXT MONTH" %in% names(df_raw)) {
  df_raw <- df_raw %>% rename(DEFAULT = `DEFAULT PAYMENT NEXT MONTH`)
} else {
  # Fallback: rename whichever column contains "DEFAULT" in its name
  target_col <- names(df_raw)[grepl("DEFAULT", names(df_raw), ignore.case = TRUE)]
  if (length(target_col) == 1) {
    df_raw <- df_raw %>% rename(DEFAULT = !!sym(target_col))
    cat("✅ Target column auto-detected and renamed:", target_col, "→ DEFAULT\n")
  } else {
    stop("Could not find the target column. Check your dataset column names.")
  }
}

# Rename PAY_0 → PAY_1 (some versions of the dataset use PAY_0)
if ("PAY_0" %in% names(df_raw)) {
  df_raw <- df_raw %>% rename(PAY_1 = PAY_0)
  cat("✅ Renamed PAY_0 → PAY_1\n")
}

# Drop the ID column if present (not a feature)
if ("ID" %in% names(df_raw)) df_raw <- df_raw %>% select(-ID)

cat("── Columns after rename:\n")
print(names(df_raw))


# ═══════════════════════════════════════════════════════════════
# SECTION 2 – DATA CLEANING
# ═══════════════════════════════════════════════════════════════

cat("\n── Missing values per column:\n")
print(colSums(is.na(df_raw)))

# ── 2.1 Remove Rows with Any Missing Values ──────────────────
df <- df_raw %>% drop_na()
cat("✅ Rows after removing NAs:", nrow(df), "\n")

# ── 2.2 Remove Obvious Duplicates ────────────────────────────
df <- df %>% distinct()
cat("✅ Rows after removing duplicates:", nrow(df), "\n")

# ── 2.3 Fix Categorical Variable Codings ─────────────────────
# EDUCATION: values 0, 5, 6 are undocumented → map to 4 (Other)
df <- df %>%
  mutate(EDUCATION = ifelse(EDUCATION %in% c(0, 5, 6), 4, EDUCATION))

# MARRIAGE: value 0 is undocumented → map to 3 (Other)
df <- df %>%
  mutate(MARRIAGE = ifelse(MARRIAGE == 0, 3, MARRIAGE))

# Ensure TARGET is integer (0/1)
df <- df %>% mutate(DEFAULT = as.integer(DEFAULT))

cat("✅ Categorical codes cleaned.\n")

# ── 2.4 Sanity Check on LIMIT_BAL ────────────────────────────
# Remove records with non-positive credit limits (data errors)
df <- df %>% filter(LIMIT_BAL > 0)
cat("✅ Removed invalid LIMIT_BAL rows. Remaining:", nrow(df), "\n")


# ═══════════════════════════════════════════════════════════════
# SECTION 3 – FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════

df <- df %>%
  mutate(
    # ── Utilization Ratio (most recent month) ─────────────────
    # How much of the credit limit is being used
    UTIL_RATIO_M1 = pmin(BILL_AMT1 / LIMIT_BAL, 1.0),   # capped at 100 %

    # ── Average Utilization (6-month average) ─────────────────
    AVG_UTIL_RATIO = pmin(
      rowMeans(select(., BILL_AMT1:BILL_AMT6)) / LIMIT_BAL, 1.0
    ),

    # ── Maximum Payment Delay (worst month in 6) ──────────────
    MAX_PAY_DELAY  = pmax(PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6),

    # ── Average Payment Delay ─────────────────────────────────
    AVG_PAY_DELAY  = rowMeans(select(., PAY_1:PAY_6)),

    # ── Payment Ratio (paid vs. billed, most recent month) ────
    PAY_RATIO_M1   = ifelse(BILL_AMT1 > 0, PAY_AMT1 / BILL_AMT1, 1),
    PAY_RATIO_M1   = pmin(PAY_RATIO_M1, 1),   # cap at 1 (overpayments → 1)

    # ── Count of Delayed Months (delay > 0) ───────────────────
    N_DELAY_MONTHS = rowSums(select(., PAY_1:PAY_6) > 0),

    # ── Bill Trend (M1 minus M6): positive = bills increasing ──
    BILL_TREND     = BILL_AMT1 - BILL_AMT6,

    # ── Readable factor labels for charts ─────────────────────
    DEFAULT_LABEL  = factor(DEFAULT, levels = c(0, 1),
                            labels = c("No Default", "Default")),
    SEX_LABEL      = factor(SEX, levels = c(1, 2),
                            labels = c("Male", "Female")),
    EDU_LABEL      = factor(EDUCATION,
                            levels = c(1, 2, 3, 4),
                            labels = c("Graduate", "University",
                                       "High School", "Other")),
    MAR_LABEL      = factor(MARRIAGE,
                            levels = c(1, 2, 3),
                            labels = c("Married", "Single", "Other")),
    # Risk Score (matching Python app: probability × 100)
    # We'll compute this after logistic regression; placeholder here
    AGE_GROUP      = cut(AGE,
                         breaks = c(20, 30, 40, 50, 60, 80),
                         labels = c("20-29","30-39","40-49","50-59","60+"),
                         include.lowest = TRUE)
  )

cat("✅ Feature engineering complete. New columns:\n")
cat("   UTIL_RATIO_M1, AVG_UTIL_RATIO, MAX_PAY_DELAY, AVG_PAY_DELAY\n")
cat("   PAY_RATIO_M1, N_DELAY_MONTHS, BILL_TREND, AGE_GROUP\n")


# ═══════════════════════════════════════════════════════════════
# SECTION 4 – EXPLORATORY DATA ANALYSIS (EDA)
# All charts are saved to an "eda_plots/" folder
# ═══════════════════════════════════════════════════════════════

if (!dir.exists("eda_plots")) dir.create("eda_plots")

default_rate <- mean(df$DEFAULT) * 100
cat(sprintf("\n── Overall Default Rate: %.1f%%\n", default_rate))

# ─────────────────────────────────────────────────────────────
# PLOT 1: Default vs Non-Default Distribution
# ─────────────────────────────────────────────────────────────
p1 <- df %>%
  count(DEFAULT_LABEL) %>%
  mutate(pct = n / sum(n) * 100,
         label = sprintf("%s\n%s (%.1f%%)", DEFAULT_LABEL,
                         format(n, big.mark = ","), pct)) %>%
  ggplot(aes(x = DEFAULT_LABEL, y = n, fill = DEFAULT_LABEL)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_text(aes(label = label), vjust = -0.4, fontface = "bold", size = 4.5) +
  scale_fill_manual(values = c("No Default" = "#48bb78", "Default" = "#fc8181")) +
  scale_y_continuous(labels = comma, expand = expansion(mult = c(0, 0.15))) +
  labs(title   = "Credit Card Default Distribution",
       subtitle = sprintf("Dataset: %s customers | Default Rate: %.1f%%",
                          format(nrow(df), big.mark=","), default_rate),
       x = NULL, y = "Number of Customers") +
  theme(axis.text.x = element_text(size = 12, face = "bold"))

ggsave("eda_plots/01_default_distribution.png", p1,
       width = 7, height = 5, dpi = 150, bg = "white")
print(p1)
cat("✅ Plot 1 saved: 01_default_distribution.png\n")

# ─────────────────────────────────────────────────────────────
# PLOT 2: Default Rate by Age Group
# ─────────────────────────────────────────────────────────────
p2 <- df %>%
  group_by(AGE_GROUP) %>%
  summarise(default_rate = mean(DEFAULT) * 100,
            count = n(), .groups = "drop") %>%
  ggplot(aes(x = AGE_GROUP, y = default_rate, fill = default_rate)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = sprintf("%.1f%%\n(n=%s)", default_rate,
                                format(count, big.mark=","))),
            vjust = -0.3, size = 3.8) +
  scale_fill_gradient(low = "#c6f6d5", high = "#fc8181",
                      name = "Default %") +
  scale_y_continuous(labels = function(x) paste0(x, "%"),
                     expand = expansion(mult = c(0, 0.15))) +
  labs(title   = "Default Rate by Age Group",
       subtitle = "Younger customers (20-29) tend to have higher default rates",
       x = "Age Group", y = "Default Rate (%)") +
  theme(legend.position = "none")

ggsave("eda_plots/02_default_by_age.png", p2,
       width = 8, height = 5, dpi = 150, bg = "white")
print(p2)
cat("✅ Plot 2 saved: 02_default_by_age.png\n")

# ─────────────────────────────────────────────────────────────
# PLOT 3: Credit Limit vs Default (Box Plot)
# ─────────────────────────────────────────────────────────────
p3 <- ggplot(df, aes(x = DEFAULT_LABEL, y = LIMIT_BAL / 1000,
                     fill = DEFAULT_LABEL)) +
  geom_violin(alpha = 0.4, trim = FALSE) +
  geom_boxplot(width = 0.2, outlier.size = 0.5, coef = 1.5) +
  scale_fill_manual(values = c("No Default" = "#68d391", "Default" = "#fc8181"),
                    guide = "none") +
  scale_y_continuous(labels = function(x) paste0("NTD ", x, "K")) +
  labs(title   = "Credit Limit Distribution by Default Status",
       subtitle = "Defaulters tend to have lower credit limits",
       x = NULL, y = "Credit Limit (NTD thousands)") +
  stat_summary(fun = mean, geom = "point", shape = 18, size = 3,
               color = "navy", position = position_dodge(0.2))

ggsave("eda_plots/03_credit_limit_vs_default.png", p3,
       width = 8, height = 5, dpi = 150, bg = "white")
print(p3)
cat("✅ Plot 3 saved: 03_credit_limit_vs_default.png\n")

# ─────────────────────────────────────────────────────────────
# PLOT 4: Payment Delay Analysis – PAY_1 to PAY_6
# ─────────────────────────────────────────────────────────────
pay_cols <- c("PAY_1","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6")
pay_labels <- paste("Month", 1:6)

pay_long <- df %>%
  select(DEFAULT_LABEL, all_of(pay_cols)) %>%
  pivot_longer(cols = all_of(pay_cols),
               names_to = "Month", values_to = "Delay") %>%
  mutate(Month = factor(Month, levels = pay_cols, labels = pay_labels))

p4 <- pay_long %>%
  group_by(Month, DEFAULT_LABEL) %>%
  summarise(avg_delay = mean(Delay), .groups = "drop") %>%
  ggplot(aes(x = Month, y = avg_delay, fill = DEFAULT_LABEL)) +
  geom_col(position = "dodge", width = 0.65) +
  scale_fill_manual(values = c("No Default" = "#68d391", "Default" = "#fc8181"),
                    name = NULL) +
  labs(title   = "Average Payment Delay by Month and Default Status",
       subtitle = "Defaulters show consistently higher payment delays across all months",
       x = "Month (1 = Most Recent)", y = "Avg Payment Delay (months)") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray40")

ggsave("eda_plots/04_payment_delay_analysis.png", p4,
       width = 9, height = 5, dpi = 150, bg = "white")
print(p4)
cat("✅ Plot 4 saved: 04_payment_delay_analysis.png\n")

# ─────────────────────────────────────────────────────────────
# PLOT 5: Default Rate by Education Level
# ─────────────────────────────────────────────────────────────
p5 <- df %>%
  group_by(EDU_LABEL) %>%
  summarise(default_rate = mean(DEFAULT) * 100,
            count = n(), .groups = "drop") %>%
  ggplot(aes(x = reorder(EDU_LABEL, -default_rate),
             y = default_rate, fill = default_rate)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = sprintf("%.1f%%", default_rate)),
            vjust = -0.4, fontface = "bold", size = 4) +
  scale_fill_gradient(low = "#bee3f8", high = "#2b6cb0", guide = "none") +
  scale_y_continuous(labels = function(x) paste0(x, "%"),
                     expand = expansion(mult = c(0, 0.15))) +
  labs(title   = "Default Rate by Education Level",
       subtitle = "Higher education correlates with lower default rates",
       x = "Education Level", y = "Default Rate (%)")

ggsave("eda_plots/05_default_by_education.png", p5,
       width = 7, height = 5, dpi = 150, bg = "white")
print(p5)
cat("✅ Plot 5 saved: 05_default_by_education.png\n")

# ─────────────────────────────────────────────────────────────
# PLOT 6: Credit Utilization vs Default Rate (scatter + trend)
# ─────────────────────────────────────────────────────────────
p6 <- df %>%
  mutate(util_bin = cut(UTIL_RATIO_M1 * 100,
                        breaks = seq(0, 100, 10), include.lowest = TRUE)) %>%
  group_by(util_bin) %>%
  summarise(default_rate = mean(DEFAULT) * 100,
            count = n(), .groups = "drop") %>%
  filter(!is.na(util_bin)) %>%
  ggplot(aes(x = util_bin, y = default_rate, group = 1)) +
  geom_col(fill = "#bee3f8", color = "white") +
  geom_line(color = "#2b6cb0", size = 1.2) +
  geom_point(color = "#2b6cb0", size = 3) +
  scale_y_continuous(labels = function(x) paste0(x, "%"),
                     expand = expansion(mult = c(0, 0.12))) +
  labs(title   = "Default Rate vs Credit Utilization Ratio",
       subtitle = "Higher utilization bins show escalating default risk",
       x = "Credit Utilization Range (%)", y = "Default Rate (%)") +
  theme(axis.text.x = element_text(angle = 30, hjust = 1, size = 9))

ggsave("eda_plots/06_utilization_vs_default.png", p6,
       width = 9, height = 5, dpi = 150, bg = "white")
print(p6)
cat("✅ Plot 6 saved: 06_utilization_vs_default.png\n")

# ─────────────────────────────────────────────────────────────
# PLOT 7: Correlation Heatmap (numeric features)
# ─────────────────────────────────────────────────────────────
numeric_features <- df %>%
  select(DEFAULT, LIMIT_BAL, AGE,
         PAY_1:PAY_6, BILL_AMT1:BILL_AMT6,
         PAY_AMT1:PAY_AMT6,
         UTIL_RATIO_M1, AVG_PAY_DELAY, N_DELAY_MONTHS) %>%
  cor(use = "complete.obs")

png("eda_plots/07_correlation_heatmap.png",
    width = 1400, height = 1100, res = 120)
corrplot(numeric_features,
         method   = "color",
         type     = "upper",
         order    = "hclust",
         tl.cex   = 0.75,
         tl.col   = "black",
         addCoef.col = "black",
         number.cex  = 0.5,
         col      = colorRampPalette(c("#fc8181","white","#68d391"))(200),
         title    = "Feature Correlation Matrix",
         mar      = c(0, 0, 2, 0))
dev.off()
cat("✅ Plot 7 saved: 07_correlation_heatmap.png\n")

cat("\n✅ All 7 EDA plots saved to eda_plots/ folder.\n")


# ═══════════════════════════════════════════════════════════════
# SECTION 5 – OPTIONAL: LOGISTIC REGRESSION MODEL
# (for comparison with the Python Random Forest)
# ═══════════════════════════════════════════════════════════════

cat("\n── Building Logistic Regression model...\n")

set.seed(42)

# Feature matrix for modelling
model_features <- c("LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
                     "PAY_1","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6",
                     "BILL_AMT1","BILL_AMT2","BILL_AMT3",
                     "BILL_AMT4","BILL_AMT5","BILL_AMT6",
                     "PAY_AMT1","PAY_AMT2","PAY_AMT3",
                     "PAY_AMT4","PAY_AMT5","PAY_AMT6",
                     "UTIL_RATIO_M1","AVG_PAY_DELAY","N_DELAY_MONTHS")

df_model <- df %>%
  select(DEFAULT, all_of(model_features)) %>%
  mutate(DEFAULT = factor(DEFAULT, levels = c(0,1),
                          labels = c("No","Yes")))

# Train / test split (80/20)
train_idx <- createDataPartition(df_model$DEFAULT, p = 0.80, list = FALSE)
train_set  <- df_model[ train_idx, ]
test_set   <- df_model[-train_idx, ]

# Fit logistic regression
lr_model <- train(
  DEFAULT ~ .,
  data      = train_set,
  method    = "glm",
  family    = "binomial",
  trControl = trainControl(method = "cv", number = 5,
                           classProbs = TRUE,
                           summaryFunction = twoClassSummary),
  metric    = "ROC"
)

# Evaluate on test set
lr_probs  <- predict(lr_model, test_set, type = "prob")[, "Yes"]
lr_preds  <- predict(lr_model, test_set)
cm        <- confusionMatrix(lr_preds, test_set$DEFAULT, positive = "Yes")

cat("\n── Logistic Regression Performance ──\n")
cat(sprintf("  Accuracy  : %.4f\n", cm$overall["Accuracy"]))
cat(sprintf("  Precision : %.4f\n", cm$byClass["Precision"]))
cat(sprintf("  Recall    : %.4f\n", cm$byClass["Recall"]))
cat(sprintf("  F1 Score  : %.4f\n", cm$byClass["F1"]))

# ROC Curve
roc_obj <- roc(as.numeric(test_set$DEFAULT == "Yes"), lr_probs)
cat(sprintf("  AUC       : %.4f\n", auc(roc_obj)))

# Save ROC plot
png("eda_plots/08_roc_curve_logistic.png", width = 700, height = 600, res = 120)
plot(roc_obj, col = "#2b6cb0", lwd = 2.5,
     main = sprintf("ROC Curve – Logistic Regression (AUC = %.3f)", auc(roc_obj)),
     legacy.axes = TRUE)
abline(a = 0, b = 1, lty = 2, col = "gray60")
dev.off()
cat("✅ Plot 8 saved: 08_roc_curve_logistic.png\n")

# Variable importance
imp <- varImp(lr_model)$importance %>%
  rownames_to_column("Feature") %>%
  arrange(desc(Overall)) %>%
  head(15)

p_imp <- ggplot(imp, aes(x = reorder(Feature, Overall), y = Overall,
                          fill = Overall)) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  scale_fill_gradient(low = "#bee3f8", high = "#2b6cb0") +
  labs(title   = "Top 15 Feature Importances (Logistic Regression)",
       subtitle = "PAY_1 (most recent delay) is the strongest predictor",
       x = NULL, y = "Importance Score")

ggsave("eda_plots/09_feature_importance.png", p_imp,
       width = 8, height = 5, dpi = 150, bg = "white")
print(p_imp)
cat("✅ Plot 9 saved: 09_feature_importance.png\n")


# ═══════════════════════════════════════════════════════════════
# SECTION 6 – EXPORT CLEANED DATASET FOR POWER BI
# ═══════════════════════════════════════════════════════════════

# Add predicted probability from logistic regression for Power BI Risk Score
df_export <- df %>%
  select(-DEFAULT_LABEL, -SEX_LABEL, -EDU_LABEL, -MAR_LABEL)  # drop R-only factors

# Compute risk probability from logistic regression on full dataset
# (for Power BI Risk Score column)
df_for_pred <- df %>%
  select(all_of(model_features)) %>%
  mutate(DEFAULT = factor(0, levels = c(0,1), labels = c("No","Yes")))  # dummy target

# Predict probability on full clean dataset
full_probs <- predict(lr_model,
                      newdata = df %>% select(all_of(model_features)),
                      type = "prob")[, "Yes"]

df_export <- df_export %>%
  mutate(
    DEFAULT_PROB   = round(full_probs, 4),
    RISK_SCORE     = round(full_probs * 100, 1),
    RISK_CATEGORY  = case_when(
      RISK_SCORE <= 30 ~ "Low",
      RISK_SCORE <= 70 ~ "Medium",
      TRUE             ~ "High"
    ),
    # Human-readable labels for Power BI slicers
    SEX_DESC       = ifelse(SEX == 1, "Male", "Female"),
    EDU_DESC       = case_when(
      EDUCATION == 1 ~ "Graduate School",
      EDUCATION == 2 ~ "University",
      EDUCATION == 3 ~ "High School",
      TRUE           ~ "Other"
    ),
    MAR_DESC       = case_when(
      MARRIAGE == 1 ~ "Married",
      MARRIAGE == 2 ~ "Single",
      TRUE          ~ "Other"
    ),
    DEFAULT_DESC   = ifelse(DEFAULT == 1, "Default", "No Default")
  )

# Write to CSV
write.csv(df_export, "cleaned_credit_data.csv", row.names = FALSE)
cat(sprintf("\n✅ Cleaned dataset exported: cleaned_credit_data.csv\n"))
cat(sprintf("   Rows: %s | Columns: %s\n",
            format(nrow(df_export), big.mark=","), ncol(df_export)))
cat("   Key new columns: RISK_SCORE, RISK_CATEGORY, DEFAULT_PROB\n")
cat("   → Import this CSV directly into Power BI Desktop\n")

# ── Summary Statistics for verification ─────────────────────
cat("\n── Summary of exported Risk Scores:\n")
print(df_export %>%
        count(RISK_CATEGORY, DEFAULT_DESC) %>%
        arrange(RISK_CATEGORY))


# ═══════════════════════════════════════════════════════════════
# SECTION 7 – SESSION INFO
# ═══════════════════════════════════════════════════════════════
cat("\n── R Session Info ──\n")
cat("R version:", R.version$version.string, "\n")
cat("Script completed successfully.\n")
cat("Outputs:\n")
cat("  📁 eda_plots/   → 9 EDA & model charts (PNG)\n")
cat("  📄 cleaned_credit_data.csv → import into Power BI\n")

# End of script
