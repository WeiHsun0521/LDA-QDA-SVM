# ==============================================================
# 乳癌良性與惡性分類
# LDA, QDA, Linear SVM, RBF SVM：可單獨執行的完整示範程式
# 本程式屬機器學習教學示例，不能作臨床診斷使用。
# --------------------------------------------------------------
# 先安裝套件（只需執行一次）：install.packages(c("MASS", "e1071"))
# 將工作目錄設為本作業資料夾（RStudio: Session > Set Working Directory）
# 檔名：01_analysis_LDA_QDA_SVM.R
# ============================================================== 

required <- c("MASS", "e1071")
not_installed <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(not_installed) > 0) {
  stop("請先執行 install.packages(c(", paste(shQuote(not_installed), collapse=", "), "))")
}

# [1] 讀取資料。若已執行 00_get_real_data.R，即優先採用真實公開資料。
real_file <- file.path("data", "real_data.csv")
demo_file <- file.path("data", "wdbc.csv")
file_in <- if (file.exists(real_file)) real_file else demo_file
if (!file.exists(file_in)) stop("找不到資料檔：", file_in)
raw <- read.csv(file_in, check.names = TRUE, stringsAsFactors = FALSE,
                na.strings = c("", "NA", "?"), fileEncoding = "UTF-8-BOM")
cat("資料來源：", file_in, "\n")
if (identical(file_in, demo_file)) {
  message("使用原始 WDBC 真實資料。")
}
if (!"Class" %in% names(raw)) stop("資料中缺少 Class 欄")

# [2] 依據臨床題目指定陰性／陽性類別。
NEGATIVE <- "B"
POSITIVE <- "M"
raw$Class <- factor(as.character(raw$Class), levels = c(NEGATIVE, POSITIVE))
if (anyNA(raw$Class)) stop("Class 有無法辨識的標籤，請檢查欄位內容")

# [2.5] 資料探索
dir.create("results", showWarnings = FALSE)
cat("樣本數：", nrow(raw), "；特徵數：", ncol(raw) - 1, "\n")
print(table(raw$Class)); print(round(prop.table(table(raw$Class)), 3))
cat("遺漏值總數：", sum(is.na(raw)), "\n")

eda_vars <- c("radius_mean", "concave_points_worst")
print(aggregate(raw[eda_vars], by = list(Class = raw$Class),
                FUN = function(x) round(c(mean = mean(x), sd = sd(x)), 3)))

png("results/eda_boxplot.png", width = 1100, height = 550, res = 125)
par(mfrow = c(1, 2))
for (v in eda_vars) boxplot(raw[[v]] ~ raw$Class, col = c("#35769A", "#C45B47"),
                            main = v, xlab = "Class", ylab = v)
dev.off()

# 特徵間相關程度（案例題會用到）
r <- cor(raw[setdiff(names(raw), "Class")])
cat("|r| > 0.9 的特徵對數：", sum(abs(r[upper.tri(r)]) > 0.9), "\n")

# 此案例沒有額外的前置清理操作。

# [3] 分割資料：一般案例採分類分層抽樣；錄音資料按受試者分組。
set.seed(20261018)
train_idx <- unlist(lapply(split(seq_len(nrow(raw)),raw$Class), function(ii) {
  sample(ii, size = floor(length(ii)*0.8))
}),use.names=FALSE)
test_idx <- setdiff(seq_len(nrow(raw)),train_idx)
train_y <- droplevels(raw$Class[train_idx])
test_y <- factor(raw$Class[test_idx], levels = levels(raw$Class))
stopifnot(length(unique(train_y)) == 2L, length(unique(test_y)) == 2L)

# [4] 建構數值設計矩陣。僅包含預測變數，Class 和識別碼不參與建模。
# model.matrix 將類別型變數轉為虛擬變數（dummy variables）。
# 類別水準由原始欄位定義，不使用反應變數做任何選取。
exclude_cols <- c("Class", "ID", "PatientID")
x_df <- raw[setdiff(names(raw), exclude_cols)]
if (ncol(x_df) < 2L) stop("至少需要兩個預測變數")
x_mf <- model.frame(~ . - 1, data = x_df, na.action = na.pass)
X <- model.matrix(~ . - 1, data = x_mf)
if (nrow(X) != nrow(raw)) stop("建立設計矩陣後樣本筆數不符")
X_train <- X[train_idx, , drop = FALSE]
X_test <- X[test_idx, , drop = FALSE]

# [5] 依訓練資料的中位數填補缺失值；測試資料沿用同一填補值。
# 不可先用全體資料計算中位數，再分割資料（避免資料洩漏）。
for (j in seq_len(ncol(X_train))) {
  med_j <- median(X_train[, j], na.rm = TRUE)
  if (!is.finite(med_j)) med_j <- 0
  X_train[is.na(X_train[, j]), j] <- med_j
  X_test[is.na(X_test[, j]), j] <- med_j
}

# [6] 刪除訓練集中的常數欄位，並僅根據訓練變異排序做無監督篩選。
variances <- apply(X_train, 2, var)
keep <- which(is.finite(variances) & variances > 1e-10)
if (length(keep) < 2) stop("可用的非定值特徵不足")
X_train <- X_train[, keep, drop = FALSE]
X_test <- X_test[, keep, drop = FALSE]
variances <- variances[keep]
if (ncol(X_train) > 100) {
  # 基因資料的維度很高：先依訓練資料變異選 100 個特徵。
  selected <- order(variances, decreasing = TRUE)[seq_len(100)]
  X_train <- X_train[, selected, drop = FALSE]
  X_test <- X_test[, selected, drop = FALSE]
}

# [7] PCA 降維：訓練集估計 PCA，測試集只投影（不可重新估計）。
# LDA 與 QDA 在高維、共線性或小樣本下可能矩陣奇異。
# 所以使用相同的 PCA 分數比較四種分類器。
pca <- prcomp(X_train, center = TRUE, scale. = TRUE)
cum_var <- summary(pca)$importance[3, ]
max_pc <- min(which(cum_var >= 0.90)[1], as.integer(min(table(train_y)) - 2L))
cat("PCA 維度：", max_pc, "，累積解釋變異：", round(cum_var[max_pc], 3), "\n")
if (max_pc < 2) stop("每一類的訓練樣本過少，無法進行穩定的 QDA")
train_PC <- as.data.frame(pca$x[, seq_len(max_pc), drop = FALSE])
test_PC <- as.data.frame(predict(pca, newdata = X_test)[, seq_len(max_pc), drop = FALSE])
names(train_PC) <- names(test_PC) <- paste0("PC", seq_len(max_pc))
train_dat <- data.frame(Class = train_y, train_PC)
test_dat <- data.frame(Class = test_y, test_PC)

# [8] 分別配適 LDA、QDA 與兩種 SVM；模型只接觸訓練資料。
fit_lda <- MASS::lda(Class ~ ., data = train_dat)
fit_qda <- tryCatch(MASS::qda(Class ~ ., data = train_dat),
                    error = function(e) {
                      warning("QDA 失敗：", conditionMessage(e)); NULL
                    })
set.seed(20261018)
tune_lin <- e1071::tune(e1071::svm, Class ~ ., data = train_dat, kernel = "linear",
                        ranges = list(cost = 10^(-2:2)))
tune_rbf <- e1071::tune(e1071::svm, Class ~ ., data = train_dat, kernel = "radial",
                        ranges = list(cost = 10^(-1:2), gamma = c(0.01, 0.05, 0.1, 0.5, 1)))
fit_linear <- tune_lin$best.model
fit_rbf    <- tune_rbf$best.model
print(tune_lin$best.parameters); print(tune_rbf$best.parameters)

mu <- colMeans(X_train); s <- apply(X_train, 2, sd)
Z_train <- scale(X_train, center = mu, scale = s)
Z_test  <- scale(X_test,  center = mu, scale = s)

for (k in levels(train_y)) {
  cat(k, "組：n =", sum(train_y == k),
      "；共變異數條件數 =", signif(kappa(cov(Z_train[train_y == k, ]), exact = TRUE), 3), "\n")
}
fit_qda_raw <- tryCatch(MASS::qda(x = Z_train, grouping = train_y),
                        error = function(e) { warning("QDA(30) 失敗：", conditionMessage(e)); NULL })

predictions <- list(
  LDA = predict(fit_lda, newdata = test_dat)$class,
  QDA = if (is.null(fit_qda)) NULL else predict(fit_qda, newdata = test_dat)$class,
  SVM_Linear = predict(fit_linear, newdata = test_dat),
  SVM_RBF = predict(fit_rbf, newdata = test_dat),
  QDA_raw30 = if (is.null(fit_qda_raw)) NULL else predict(fit_qda_raw, Z_test)$class
)

# [9] 混淆矩陣與分類指標：病患陽性類別為 POSITIVE。
# Sensitivity=TP/(TP+FN)，Specificity=TN/(TN+FP)。
metrics <- function(actual, predicted, positive) {
  actual <- as.character(actual)
  predicted <- as.character(predicted)
  TP <- sum(actual==positive & predicted==positive)
  FN <- sum(actual==positive & predicted!=positive)
  TN <- sum(actual!=positive & predicted!=positive)
  FP <- sum(actual!=positive & predicted==positive)
  div <- function(a,b) if (b==0) NA_real_ else a/b
  sens <- div(TP, TP+FN)
  spec <- div(TN, TN+FP)
  precision <- div(TP, TP+FP)
  f1 <- div(2*precision*sens, precision+sens)
  c(Accuracy=div(TP+TN,TP+TN+FP+FN), Sensitivity=sens,
    Specificity=spec, Precision=precision, F1=f1,
    BalancedAccuracy=mean(c(sens,spec), na.rm=TRUE))
}

predictions <- predictions[!vapply(predictions,is.null,logical(1))]
score_tbl <- do.call(rbind, lapply(predictions, function(z)
  metrics(test_y,z,POSITIVE)))
score_tbl <- data.frame(Method=rownames(score_tbl), score_tbl,
                        row.names=NULL,check.names=FALSE)

# [10] 結果輸出（包含 CSV / TXT / PNG）。
if (!dir.exists("results")) dir.create("results")
write.csv(score_tbl, "results/model_metrics.csv",row.names=FALSE,fileEncoding="UTF-8")
pred_csv <- data.frame(RowID=test_idx,Actual=as.character(test_y))
# 一般資料不需要受試者 ID。
for (nm in names(predictions)) pred_csv[[nm]] <- as.character(predictions[[nm]])
write.csv(pred_csv,"results/test_predictions.csv",row.names=FALSE,fileEncoding="UTF-8")

report <- capture.output({
  cat("案例：乳癌良性與惡性分類\n")
  cat("資料檔：",file_in,"\n")
  cat("總筆數：",nrow(raw),"；訓練：",length(train_idx),
      "；測試：",length(test_idx),"\n")
  cat("類別次數：\n"); print(table(raw$Class))
  cat("訓練用特徵數：",ncol(X_train),"；PCA 維度：",max_pc,"\n")
  cat("\n模型比較（測試集）\n")
  cat("Linear SVM 最佳 cost =", tune_lin$best.parameters$cost, "\n")
  cat("RBF SVM 最佳 cost =", tune_rbf$best.parameters$cost,
      "；gamma =", tune_rbf$best.parameters$gamma, "\n")
  print(score_tbl,row.names=FALSE,digits=3)
  for (nm in names(predictions)) {
    cat("\n",nm,"\n",sep="")
    print(table(Actual=factor(test_y,levels=c(NEGATIVE,POSITIVE)),
                Predicted=factor(predictions[[nm]],levels=c(NEGATIVE,POSITIVE))))
  }
  # 本案例沒有重複受試者的錄音聚合評估。
  cat("\n重要提醒：資料集表現不代表任何模型具有臨床診斷效力。\n")
  cat("調整 cost / gamma 時，應在訓練資料內以交叉驗證選參數。\n")
})
writeLines(report,"results/analysis_report.txt",useBytes=TRUE)
cat(paste(report,collapse="\n"),"\n")

# [11] 繪製 PCA 空間與四種分類器的表現比較。
png("results/pca_plot.png",width=950,height=700,res=125)
plot(train_PC$PC1,train_PC$PC2,
     col=ifelse(train_y==POSITIVE,"#C45B47","#35769A"),
     pch=19, xlab="PC1",ylab="PC2",
     main="訓練資料 PCA 投影（僅為視覺呈現）")
legend("topright",legend=c(NEGATIVE,POSITIVE),
       col=c("#35769A","#C45B47"),pch=19,bty="n")
dev.off()

png("results/metric_comparison.png",width=1050,height=690,res=125)
barplot(t(as.matrix(score_tbl[,c("Accuracy","Sensitivity","Specificity")])),
        beside=TRUE,ylim=c(0.9,1),xpd = FALSE,names.arg=score_tbl$Method,
        col=c("#35769A","#C45B47","#67A692"),
        main="LDA / QDA / SVM 比較（測試資料）",ylab="分類指標")
legend("bottomright",legend=c("Accuracy","Sensitivity","Specificity"),
       fill=c("#35769A","#C45B47","#67A692"),bty="n",bg = "white")
dev.off()
cat("\n分析完成。結果儲存於 results/。\n")

# [12] 穩定性檢驗：重複 50 次分層隨機切分，比較兩種 QDA
res <- t(replicate(50, {  idx <- unlist(lapply(split(seq_len(nrow(raw)), raw$Class),
                                               function(ii) sample(ii, floor(length(ii) * 0.8))))
Xtr <- X[idx, ]; Xte <- X[-idx, ]; ytr <- raw$Class[idx]; yte <- raw$Class[-idx]
m <- colMeans(Xtr); sdv <- apply(Xtr, 2, sd)
p <- prcomp(Xtr, center = TRUE, scale. = TRUE)
c(QDA_PC7   = mean(predict(MASS::qda(p$x[, 1:7], ytr), predict(p, Xte)[, 1:7])$class == yte),
  QDA_raw30 = mean(predict(MASS::qda(scale(Xtr, m, sdv), ytr), scale(Xte, m, sdv))$class == yte))}))
round(apply(res, 2, function(x) c(mean = mean(x), sd = sd(x))), 4)
for (k in levels(train_y)) cat(k, "組 PC7 條件數 =",
                               signif(kappa(cov(train_PC[train_y == k, ]), exact = TRUE), 3), "\n")
#成對比較
d <- res[, "QDA_PC7"] - res[, "QDA_raw30"]
cat("平均差異：", round(mean(d), 4),
    "；PC7 較佳：", sum(d > 0), "次；平手：", sum(d == 0),
    "次；raw30 較佳：", sum(d < 0), "次\n")

# [13] 各模型混淆矩陣圖（每個模型一張）
for (nm in names(predictions)) {
  cm <- table(Actual    = factor(test_y, levels = c(NEGATIVE, POSITIVE)),
              Predicted = factor(predictions[[nm]], levels = c(NEGATIVE, POSITIVE)))
  lab <- matrix(c("TN", "FN", "FP", "TP"), 2)   # 列 = 實際 B、M；欄 = 預測 B、M
  
  png(sprintf("results/cm_%s.png", nm), width = 700, height = 640, res = 125)
  par(mar = c(5, 5, 4, 2))
  plot(NA, xlim = c(0.5, 2.5), ylim = c(0.5, 2.5), axes = FALSE,
       xlab = "預測類別", ylab = "實際類別", main = paste0(nm, " 混淆矩陣"))
  axis(1, at = 1:2, labels = c("B（良性）", "M（惡性）"), tick = FALSE)
  axis(2, at = 2:1, labels = c("B（良性）", "M（惡性）"), tick = FALSE)
  
  for (i in 1:2) for (j in 1:2) {
    n   <- cm[i, j]
    col <- if (i == j) "#35769A" else if (n > 0) "#C45B47" else "grey92"
    txt <- if (col == "grey92") "grey30" else "white"
    rect(j - 0.5, 3 - i - 0.5, j + 0.5, 3 - i + 0.5, col = col, border = "white", lwd = 4)
    text(j, 3 - i + 0.08, n, cex = 2.2, font = 2, col = txt)
    text(j, 3 - i - 0.22, lab[i, j], cex = 1, col = txt)
  }
  dev.off()
}