
library("tidyverse")
library("ggplot2")
library("GGally")
library("rsample")



## PART 1: DATA LOADING AND INSPECTION

heart <- readr::read_csv("https://www.maths.dur.ac.uk/users/hailiang.du/assignment_data/heart_failure.csv")
View(heart)
skimr::skim(heart)

heart$anaemia <- factor(heart$anaemia, labels = c("no", "yes"))
heart$diabetes <- factor(heart$diabetes, labels = c("no", "yes"))
heart$high_blood_pressure <- factor(heart$high_blood_pressure, labels = c("no", "yes"))
heart$sex <- factor(heart$sex, labels = c("female", "male"))
heart$smoking <- factor(heart$smoking, labels = c("no", "yes"))
heart$fatal_mi <- factor(heart$fatal_mi, labels = c("survived", "died"))

skimr::skim(heart)

table(heart$fatal_mi)

DataExplorer::plot_bar(heart, ncol = 3)
DataExplorer::plot_bar(heart, by = "fatal_mi", ncol = 2, title = "Distribution of Categorical Variables by Fatal MI Outcome",
                       theme_config = list(plot.title = element_text(hjust = 0.5, size = 14, face = "bold"),
                                           legend.position = "bottom"))


DataExplorer::plot_histogram(heart, ncol = 3)
DataExplorer::plot_histogram(heart, by = "fatal_mi", ncol = 3)

DataExplorer::plot_boxplot(heart, by = "fatal_mi", ncol = 3, title="Distribution of Numerical Variables by Fatal MI Outcome",
                           theme_config = list(plot.title = element_text(hjust = 0.5, size = 14, face = "bold"),
                                               axis.title.x = element_blank()))

## Histograms for numerical data:
ggplot(heart, aes(x = age)) + geom_histogram()
ggplot(heart, aes(x = creatinine_phosphokinase)) + geom_histogram()
ggplot(heart, aes(x = ejection_fraction)) + geom_histogram()
ggplot(heart, aes(x = platelets)) + geom_histogram()
ggplot(heart, aes(x = serum_creatinine)) + geom_histogram()
ggplot(heart, aes(x = serum_sodium)) + geom_histogram()
ggplot(heart, aes(x = time)) + geom_histogram()

## Bar plots for categorical data:
ggplot(heart, aes(x = anaemia, fill = fatal_mi)) + geom_bar(position = "fill")
ggplot(heart, aes(x = diabetes, fill = fatal_mi)) + geom_bar(position = "fill")
ggplot(heart, aes(x = high_blood_pressure, fill = fatal_mi)) + geom_bar(position = "fill")
ggplot(heart, aes(x = sex, fill = fatal_mi)) + geom_bar(position = "fill")
ggplot(heart, aes(x = smoking, fill = fatal_mi)) + geom_bar(position = "fill")

## Box plots for numeric data by fatal_mi outcome:
ggplot(heart, aes(x = fatal_mi, y = age)) + geom_boxplot()
ggplot(heart, aes(x = fatal_mi, y = creatinine_phosphokinase)) + geom_boxplot()
ggplot(heart, aes(x = fatal_mi, y = ejection_fraction)) + geom_boxplot()
ggplot(heart, aes(x = fatal_mi, y = platelets)) + geom_boxplot()
ggplot(heart, aes(x = fatal_mi, y = serum_creatinine)) + geom_boxplot()
ggplot(heart, aes(x = fatal_mi, y = serum_sodium)) + geom_boxplot()
ggplot(heart, aes(x = fatal_mi, y = time)) + geom_boxplot()

## Pairs plot:
ggpairs(heart |> select(fatal_mi, time, serum_creatinine, serum_sodium, ejection_fraction, age),
        aes(color = fatal_mi))

numeric_vars <- heart |> select(time, serum_creatinine, serum_sodium, ejection_fraction, age, platelets, creatinine_phosphokinase)
cor(numeric_vars)

## A final summary of variable types
variable_summary <- data.frame(
  Variable = names(heart),
  Datatype = sapply(heart, class)
)
variable_summary





## Load in all necessary libraries:
library("tidyverse")
library("ggplot2")
library("GGally")
library("rsample")
library("data.table")
library("mlr3verse")
library("pROC")

## Define the task and the positive outcome:
heart_task <- TaskClassif$new(id = "HeartFailure",
                              backend = heart, 
                              target = "fatal_mi",
                              positive = "died")

## Define the resampling strategy:
set.seed(123)
cv5 <- rsmp("cv", folds = 5)
cv5$instantiate(heart_task)


## Define a baseline classifier to beat:
lrn_baseline <- lrn("classif.featureless", predict_type = "prob")
heart_baseline <- resample(heart_task, lrn_baseline, cv5, store_models = TRUE)

baseline_results <- heart_baseline$aggregate(msrs(c(
  "classif.ce",
  "classif.tpr",
  "classif.fpr",
  "classif.tnr",
  "classif.fnr",
  "classif.logloss",
  "classif.auc"
)))

baseline_table <- as.data.frame(baseline_results)
row_names <- c("Classification Error", "TPR", "FPR", "TNR", "FNR", "Log Loss", "AUC")
rownames(baseline_table) <- row_names
baseline_table


## Now define the logistic regression classifier:
set.seed(123)
lrn_logreg <- lrn("classif.log_reg", predict_type = "prob")
heart_logreg <- resample(heart_task, lrn_logreg, cv5, store_models = TRUE)

logreg_results <- heart_logreg$aggregate(msrs(c(
  "classif.ce",
  "classif.tpr",
  "classif.fpr",
  "classif.tnr",
  "classif.fnr",
  "classif.logloss",
  "classif.auc"
)))

logreg_table <- as.data.frame(logreg_results)
row_names <- c("Classification Error", "TPR", "FPR", "TNR", "FNR", "Log Loss", "AUC")
rownames(logreg_table) <- row_names
logreg_table


## Now for the random forest:
set.seed(123)
lrn_ranfor <- lrn("classif.ranger", predict_type = "prob")
heart_ranfor <- resample(heart_task, lrn_ranfor, cv5, store_models = TRUE)

ranfor_results <- heart_ranfor$aggregate(msrs(c(
  "classif.ce",
  "classif.tpr",
  "classif.fpr",
  "classif.tnr",
  "classif.fnr",
  "classif.logloss",
  "classif.auc"
)))

ranfor_table <- as.data.frame(ranfor_results)
row_names <- c("Classification Error", "TPR", "FPR", "TNR", "FNR", "Log Loss", "AUC")
rownames(ranfor_table) <- row_names
ranfor_table


## Now a regularised logistic regression model:
set.seed(123)
lrn_glmnet <- lrn("classif.glmnet", predict_type = "prob")
pl_glmnet <- po("encode") %>>% po(lrn_glmnet)
heart_glmnet <- resample(heart_task, pl_glmnet, cv5, store_models = TRUE)

glmnet_results <- heart_glmnet$aggregate(msrs(c(
  "classif.ce",
  "classif.tpr",
  "classif.fpr",
  "classif.tnr",
  "classif.fnr",
  "classif.logloss",
  "classif.auc"
)))

glmnet_table <- as.data.frame(glmnet_results)
row_names <- c("Classification Error", "TPR", "FPR", "TNR", "FNR", "Log Loss", "AUC")
rownames(glmnet_table) <- row_names
glmnet_table


## Now a comparison table to show the four model differences:
model_comparison <- data.frame(
  Baseline = as.numeric(baseline_results),
  Logistic_Regression = as.numeric(logreg_results),
  Regularised_Logistic_Regression = as.numeric(glmnet_results),
  Random_Forest = as.numeric(ranfor_results)
)
row_names <- c("Classification Error", "TPR", "FPR", "TNR", "FNR", "Log Loss", "AUC")
col_names <- c("Baseline", "Logistic Regression", "GLMNET", "Random Forest")
rownames(model_comparison) <- row_names
colnames(model_comparison) <- col_names
model_comparison


## HYPERPARAMETER TUNING FOR RANDOM FOREST

lrn("classif.ranger")$param_set


set.seed(123)
lrn_ranfor1 <- lrn("classif.ranger", predict_type = "prob", mtry = 1, seed=123)
lrn_ranfor2 <- lrn("classif.ranger", predict_type = "prob", mtry = 2, seed=123)
lrn_ranfor3 <- lrn("classif.ranger", predict_type = "prob", mtry = 3, seed=123)
lrn_ranfor4 <- lrn("classif.ranger", predict_type = "prob", mtry = 4, seed=123)
lrn_ranfor5 <- lrn("classif.ranger", predict_type = "prob", mtry = 5, seed=123)
lrn_ranfor6 <- lrn("classif.ranger", predict_type = "prob", mtry = 6, seed=123)
lrn_ranfor7 <- lrn("classif.ranger", predict_type = "prob", mtry = 7, seed=123)
lrn_ranfor8 <- lrn("classif.ranger", predict_type = "prob", mtry = 8, seed=123)
lrn_ranfor9 <- lrn("classif.ranger", predict_type = "prob", mtry = 9, seed=123)
lrn_ranfor10 <- lrn("classif.ranger", predict_type = "prob", mtry = 10, seed=123)
lrn_ranfor11 <- lrn("classif.ranger", predict_type = "prob", mtry = 11, seed=123)
lrn_ranfor12 <- lrn("classif.ranger", predict_type = "prob", mtry = 12, seed=123)

mtry_res <- benchmark(data.table(
  task       = list(heart_task),
  learner    = list(lrn_ranfor1,
                    lrn_ranfor2,
                    lrn_ranfor3,
                    lrn_ranfor4,
                    lrn_ranfor5,
                    lrn_ranfor6,
                    lrn_ranfor7,
                    lrn_ranfor8,
                    lrn_ranfor9,
                    lrn_ranfor10,
                    lrn_ranfor11,
                    lrn_ranfor12),
  resampling = list(cv5)
), store_models = TRUE)

mtry_res$aggregate(list(msr("classif.ce"),
                        msr("classif.tpr"),
                        msr("classif.fpr"),
                        msr("classif.tnr"),
                        msr("classif.fnr"),
                        msr("classif.logloss")))



set.seed(123)
lrn_ranfor2.1 <- lrn("classif.ranger", predict_type = "prob", mtry = 2, min.node.size = 1, seed=123)
lrn_ranfor2.2 <- lrn("classif.ranger", predict_type = "prob", mtry = 2, min.node.size = 2, seed=123)
lrn_ranfor2.5 <- lrn("classif.ranger", predict_type = "prob", mtry = 2, min.node.size = 5, seed=123)
lrn_ranfor2.10 <- lrn("classif.ranger", predict_type = "prob", mtry = 2, min.node.size = 10, seed=123)
lrn_ranfor2.20 <- lrn("classif.ranger", predict_type = "prob", mtry = 2, min.node.size = 20, seed=123)

lrn_ranfor3.1 <- lrn("classif.ranger", predict_type = "prob", mtry = 3, min.node.size = 1, seed=123)
lrn_ranfor3.2 <- lrn("classif.ranger", predict_type = "prob", mtry = 3, min.node.size = 2, seed=123)
lrn_ranfor3.5 <- lrn("classif.ranger", predict_type = "prob", mtry = 3, min.node.size = 5, seed=123)
lrn_ranfor3.10 <- lrn("classif.ranger", predict_type = "prob", mtry = 3, min.node.size = 10, seed=123)
lrn_ranfor3.20 <- lrn("classif.ranger", predict_type = "prob", mtry = 3, min.node.size = 20, seed=123)

lrn_ranfor5.1 <- lrn("classif.ranger", predict_type = "prob", mtry = 5, min.node.size = 1, seed=123)
lrn_ranfor5.2 <- lrn("classif.ranger", predict_type = "prob", mtry = 5, min.node.size = 2, seed=123)
lrn_ranfor5.5 <- lrn("classif.ranger", predict_type = "prob", mtry = 5, min.node.size = 5, seed=123)
lrn_ranfor5.10 <- lrn("classif.ranger", predict_type = "prob", mtry = 5, min.node.size = 10, seed=123)
lrn_ranfor5.20 <- lrn("classif.ranger", predict_type = "prob", mtry = 5, min.node.size = 20, seed=123)

node_res <- benchmark(data.table(
  task       = list(heart_task),
  learner    = list(lrn_ranfor2.1,
                    lrn_ranfor2.2,
                    lrn_ranfor2.5,
                    lrn_ranfor2.10,
                    lrn_ranfor2.20,
                    lrn_ranfor3.1,
                    lrn_ranfor3.2,
                    lrn_ranfor3.5,
                    lrn_ranfor3.10,
                    lrn_ranfor3.20,
                    lrn_ranfor5.1,
                    lrn_ranfor5.2,
                    lrn_ranfor5.5,
                    lrn_ranfor5.10,
                    lrn_ranfor5.20),
  resampling = list(cv5)
), store_models = TRUE)

node_res$aggregate(list(msr("classif.ce"),
                        msr("classif.tpr"),
                        msr("classif.fpr"),
                        msr("classif.tnr"),
                        msr("classif.fnr"),
                        msr("classif.logloss")))


mtry_table <- mtry_res$aggregate(list(msr("classif.ce"), msr("classif.tpr"), msr("classif.fpr"), msr("classif.tnr"), msr("classif.fnr"))) |> select(classif.ce, , classif.tpr, classif.fpr, classif.tnr, classif.fnr)

mtry_table$mtry <- 1:12
setcolorder(mtry_table, c("mtry", "classif.ce", "classif.tpr", "classif.fpr", "classif.tnr", "classif.fnr"))
mtry_table

ggplot(mtry_table, aes(x = mtry, y = classif.ce)) + geom_line() + geom_point() +
  
  labs(
    title = "Classification Error vs mtry Value (Random Forest)",
    x = "mtry Value",
    y = "Classification Error"
  ) + 
  
  scale_x_continuous(breaks = 1:12) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


ggplot(mtry_table, aes(x = mtry, y = classif.fnr)) + geom_line() + geom_point() +
  
  labs(
    title = "FNR vs mtry Value (Random Forest)",
    x = "mtry Value",
    y = "FNR"
  ) + 
  
  scale_x_continuous(breaks = 1:12) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


params <- expand.grid(
  min.node.size = c(1,2,5,10,20),
  mtry = c(2,3,5)
)

node_info <- node_res$aggregate(list(msr("classif.ce"), msr("classif.tpr"), msr("classif.fpr"), msr("classif.tnr"), msr("classif.fnr"))) |> select(classif.ce, , classif.tpr, classif.fpr, classif.tnr, classif.fnr)
node_table <- cbind(params, node_info)
setcolorder(node_table, c("mtry", "min.node.size", "classif.ce", "classif.tpr", "classif.fpr", "classif.tnr", "classif.fnr"))
node_table

ggplot(node_table, aes(
  x = factor(min.node.size), 
  y = classif.ce, 
  colour = factor(mtry),
  group = mtry)) + geom_line() + geom_point() +
  
  labs(
    title = "Classification Error vs min.node.size (Random Forest)",
    x = "min.node.size",
    y = "Classification Error"
  ) + 
  
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))


ggplot(node_table, aes(
  x = factor(min.node.size), 
  y = classif.fnr,
  colour = factor(mtry),
  group = mtry)) + geom_line() + geom_point() +
  
  labs(
    title = "FNR vs min.node.size (Random Forest)",
    x = "min.node.size",
    y = "FNR"
  ) + 
  
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))



## HYPERPARAMETER TUNING FOR GLMNET

#LAMBDA -> strength of regularisation 
#ALPHA -> type of regularisation (0=ridge, 1=lasso, between is mix of both)


set.seed(123)
lrn_glmnet0_1 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0, lambda = 0.0001)
lrn_glmnet0_2 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0, lambda = 0.001)
lrn_glmnet0_3 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0, lambda = 0.01)
lrn_glmnet0_4 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0, lambda = 0.1)
lrn_glmnet0.5_1 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0.5, lambda = 0.0001)
lrn_glmnet0.5_2 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0.5, lambda = 0.001)
lrn_glmnet0.5_3 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0.5, lambda = 0.01)
lrn_glmnet0.5_4 <- lrn("classif.glmnet", predict_type = "prob", alpha = 0.5, lambda = 0.1)
lrn_glmnet1_1 <- lrn("classif.glmnet", predict_type = "prob", alpha = 1, lambda = 0.0001)
lrn_glmnet1_2 <- lrn("classif.glmnet", predict_type = "prob", alpha = 1, lambda = 0.001)
lrn_glmnet1_3 <- lrn("classif.glmnet", predict_type = "prob", alpha = 1, lambda = 0.01)
lrn_glmnet1_4 <- lrn("classif.glmnet", predict_type = "prob", alpha = 1, lambda = 0.1)

pl0_1 <- po("encode") %>>% lrn_glmnet0_1
pl0_2 <- po("encode") %>>% lrn_glmnet0_2
pl0_3 <- po("encode") %>>% lrn_glmnet0_3
pl0_4 <- po("encode") %>>% lrn_glmnet0_4
pl0.5_1 <- po("encode") %>>% lrn_glmnet0.5_1
pl0.5_2 <- po("encode") %>>% lrn_glmnet0.5_2
pl0.5_3 <- po("encode") %>>% lrn_glmnet0.5_3
pl0.5_4 <- po("encode") %>>% lrn_glmnet0.5_4
pl1_1 <- po("encode") %>>% lrn_glmnet1_1
pl1_2 <- po("encode") %>>% lrn_glmnet1_2
pl1_3 <- po("encode") %>>% lrn_glmnet1_3
pl1_4 <- po("encode") %>>% lrn_glmnet1_4

glmnet_res <- benchmark(data.table(
  task = list(heart_task),
  learner = list(pl0_1, 
                 pl0_2, 
                 pl0_3,
                 pl0_4,
                 pl0.5_1,
                 pl0.5_2,
                 pl0.5_3,
                 pl0.5_4,
                 pl1_1,
                 pl1_2,
                 pl1_3,
                 pl1_4),
  resampling = list(cv5)
), store_models = TRUE)

glmnet_res$aggregate(list(msr("classif.ce"),
                          msr("classif.tpr"),
                          msr("classif.fpr"),
                          msr("classif.tnr"),
                          msr("classif.fnr"),
                          msr("classif.logloss")))


## MODEL PERFORMANCE


## Final model performance table:
final_model <- node_table %>%
  filter(mtry == 5, min.node.size == 2)

final_model



## Now a confusion matrix:
chosen_row <- which(node_table$mtry == 5 & node_table$min.node.size == 2)

final_pred <- node_res$resample_result(chosen_row)$prediction()
pred_test_res <- final_pred$prob[, 2] |> (`>`)(0.5) |> as.integer()
pred_class <- factor(pred_test_res, labels = c("died", "survived"))

table(Predicted = pred_class, Truth = final_pred$truth)


glmnet_pred <- glmnet_res$resample_result(11)$prediction()
pred_test_res_glmnet <- glmnet_pred$prob[, 2] |> (`>`)(0.5) |> as.integer()
pred_class_glmnet <- factor(pred_test_res_glmnet, labels = c("died", "survived"))

table(Predicted = pred_class_glmnet, Truth = glmnet_pred$truth)




## ROC Curve:
set.seed(123)
roc_curve_ranfor <- roc(final_pred$truth, final_pred$prob[,2])
roc_curve_glmnet <- roc(glmnet_pred$truth, glmnet_pred$prob[,2])
auc_rf <- auc(roc_curve_ranfor)
auc_glmnet <- auc(roc_curve_glmnet)

plot(roc_curve_ranfor, col = "blue", main = "ROC Curve for Chosen Random Forest and GLMNET")
lines(roc_curve_glmnet, col = "red")

legend("bottomright",
       legend = c(
         paste("Random Forest (AUC =", round(auc_rf,3), ")"),
         paste("GLMNET (AUC =", round(auc_glmnet,3), ")")
       ),
       col = c("blue", "red"),
       lwd = 2)




## Now for a final comparison table that includes logloss to show confidence and calibration of predictions:

#The random forest has a lower log loss than the GLMNET model, indicating that it produces more accurate and better-calibrated probability predictions, 
#with greater confidence assigned to correct outcomes and less overconfidence on incorrect ones.

rf_logloss <- node_res$resample_result(chosen_row)$aggregate(msr("classif.logloss"))
glmnet_logloss <- glmnet_res$resample_result(11)$aggregate(msr("classif.logloss"))

final_comparison <- data.frame(
  Model = c("Random Forest", "GLMNET"),
  CE = c(
    node_res$resample_result(chosen_row)$aggregate(msr("classif.ce")),
    glmnet_res$resample_result(11)$aggregate(msr("classif.ce"))
  ),
  LogLoss = c(rf_logloss, glmnet_logloss),
  AUC = c(auc_rf, auc_glmnet),
  FNR = c(
    node_res$resample_result(chosen_row)$aggregate(msr("classif.fnr")),
    glmnet_res$resample_result(11)$aggregate(msr("classif.fnr"))
  )
)

final_comparison




## Random forest accuracy:
ranfor_acc <- node_res$resample_result(chosen_row)$aggregate(msr("classif.acc"))
ranfor_acc



#------------------------------------------------------------------------------
# Sources used in code development:
# https://www.geeksforgeeks.org/r-language/how-do-you-create-a-factor-variable-in-r/
# https://www.geeksforgeeks.org/r-language/dataexplorer-in-r/
# https://ggplot2.tidyverse.org/reference/ggtheme.html
# https://www.statology.org/expand-grid-r/
# https://www.geeksforgeeks.org/r-language/plotting-roc-curve-in-r-programming/
#------------------------------------------------------------------------------




































