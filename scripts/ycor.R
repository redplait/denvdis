library('corrr')
library(ggcorrplot)
# for fviz_eig
library(factoextra)
args = commandArgs(trailingOnly=TRUE)
if (length(args)!=1) {
  stop("one argument must be supplied (input csv file)\n", call.=FALSE)
} else {
  # R has start array index 1
  data <- read.csv(file = args[1])
  # temporary remove instruction names
  data <- data[,-2]
  if ( 0 == sd(data$dual) ) {
    # and dual bcs it has zero deviation
    cat("remove dual\n")
    data <- data[,-grep('dual', colnames(data))]
  }
  # and the same for lat
  if ( 0 == sd(data$lat) ) {
    cat("remove lat\n")
    data <- data[,-grep('lat', colnames(data))]
  }
  # scale
  data$stall <- scale(data$stall)
  data$min_wait <- scale(data$min_wait)
  # calc correlation matrix
  corr_matrix <- cor(data)
  summary(corr_matrix)
  # draw it
  p <- ggcorrplot(corr_matrix,
           hc.order = TRUE,
           type = "lower",
           lab = TRUE)
  ggsave(sub("csv", "png", args[1]), plot = p)
  # pca
  data.pca <- princomp(data)
  summary(data.pca)
  # draw eigens
  p <- fviz_eig(data.pca, addlabels = TRUE)
  ggsave(sub("csv", "eig.png", args[1]), plot = p)
  p <- fviz_pca_var(data.pca, col.var = "black")
  ggsave(sub("csv", "pca.png", args[1]), plot = p)
}