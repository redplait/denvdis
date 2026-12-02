library(dplyr)
library(tidyr)
library(purrr)
library(data.table)
args = commandArgs(trailingOnly=TRUE)
if (length(args)!=1) {
  stop("one argument must be supplied (input csv file)\n", call.=FALSE)
} else {
  # R has start array index 1
  df <- read.csv(file = args[1])
  if ( 0 == sd(df$dual) ) {
    # and dual bcs it has zero deviation
    df <- df[1:(length(df)-1)]
  }
  # mark instruction names as categorial
  df$name <- factor(df$name, ordered=FALSE, levels=unique(df$name))
  # make array of columns
  dt <- as.data.table(df)
  cols <- names(df)[which(names(df) == "yield"):which(names(df) == "min_wait")]
  # filter out too short, min len in KC
  KC <- 2
  valid_names <- df %>% distinct(name, across(c("stall"))) %>% count(name, name = "n_distinct") %>% filter(n_distinct > KC) %>% pull(name)
  clustered_by_cat <- dt %>%
   filter(name %in% valid_names) %>%
   group_by(name) %>%
   nest() %>%
   mutate(
    km = map(data, ~ kmeans(scale(select(.x, c("stall"))), centers = KC, nstart = 25)),
    data = map2(data, km, ~ mutate(.x, cluster = .y$cluster))
   ) %>%
  unnest(data) %>%
  select(-km)
  # check what we have
  cluster_summary <- clustered_by_cat %>%
  group_by(name, cluster) %>%
  summarise(
    n = n(),
    y_count = sum(yield == 1),
    y_rate = mean(yield == 1),
    across(
      c(yield, stall, min_wait),
      list(min = min, median = median, max = max),
      .names = "{.col}_{.fn}"
    ),
    .groups = "drop"
  ) %>%
  arrange(name, desc(y_rate))
  filtered <- cluster_summary %>% filter(y_rate > 0) %>% select(name, cluster, n, y_count, y_rate, starts_with("wait_"), starts_with("stall_"))
  print(filtered, n=Inf)
}