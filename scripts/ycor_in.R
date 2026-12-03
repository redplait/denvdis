library(FactoMineR)
# for fviz_eig
library(factoextra)
args = commandArgs(trailingOnly=TRUE)
if (length(args)!=1) {
  stop("one argument must be supplied (input csv file)\n", call.=FALSE)
} else {
  # R has start array index 1
  data <- read.csv(file = args[1])
  # conv instruction names
#  data$name <- factor(data$name, ordered=FALSE, levels=c("BMOV","BRA","BREAK","BRX","BSSY","BSYNC","CALL","CS2R","DADD","DFMA","DMUL","F2I","FSEL","HFMA2","I2F","IABS","IADD3","IMAD","IMNMX","ISETP","LD","LDC","LDCU","LDG","LDL","LEA","LOP3","MOV","MUFU","NOP","P2R","PLOP3","POPC","PRMT","R2P","R2UR","RET","SEL","SGXT","SHF","ST","STAS","STL","UISETP","UMOV"))
  data$name <- factor(data$name, ordered=FALSE, levels=unique(data$name))
  if ( 0 == sd(data$dual) ) {
    # and dual bcs it has zero deviation
    cat("remove dual\n")
    data <- data[,-grep('dual', colnames(data))]
  }
  has_lat <- 1
  # and the same for lat
  if ( 0 == sd(data$lat) ) {
    cat("remove lat\n")
    has_lat <- 0
    data <- data[,-grep('lat', colnames(data))]
  }
  # stolen from https://www.r-bloggers.com/2022/11/pca-for-categorical-variables-in-r/
  # famd
  famd <- FAMD(data,graph=FALSE)
  summary(famd)
  # draw - took several hours
  # p <- fviz_famd_ind(famd, col.ind = "cos2", repel = TRUE)
  # ggsave(sub("csv", "famd.png", args[1]), plot = p)
  # MCA - all columns must be factors
  data$yield <- as.factor(data$yield)
  data$wdb <- as.factor(data$wdb)
  data$rdb <- as.factor(data$rdb)
  data$stall <- as.factor(data$stall)
  data$wait <- as.factor(data$wait)
  data$min_wait <- as.factor(data$min_wait)
  if ( has_lat ) {
    data$lat <- as.factor(data$lat)
  }
  mca <- MCA(data,graph=FALSE)
  summary(mca)
  p <- fviz_mca_biplot(mca,
               repel = TRUE,
               ggtheme = theme_minimal())
  ggsave(sub("csv", "mca.png", args[1]), plot = p)
}