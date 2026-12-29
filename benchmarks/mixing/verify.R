library(posterior)
folder <- commandArgs(trailingOnly = TRUE)[1]
lines <- readLines(file.path(folder, "matrices.tsv"))
reference <- do.call(rbind, lapply(strsplit(lines, "\t"), function(item) {
  x <- matrix(as.numeric(item[-(1:4)]), ncol = as.integer(item[4]))
  # Match the two <= indicators in ArviZ, including ties at the upper quantile.
  aligned <- min(ess_basic(x <= quantile(x, .05)), ess_basic(x <= quantile(x, .95)))
  data.frame(group = item[1], stream = item[2], variable = item[3],
             rhatR = rhat(x), bulkR = ess_bulk(x), tailR = ess_tail(x), alignedTailR = aligned)
}))
keys <- c("group", "stream", "variable")
results <- read.delim(file.path(folder, "metrics.tsv"))
both <- merge(results, reference, by = keys)
stopifnot(nrow(both) == nrow(reference))
both$dRhat <- abs(both$rhatR - both$rhat)
both$dBulk <- abs(both$bulkR - both$bulk)
both$dTail <- abs(both$tailR - both$tail)
both$dAlignedTail <- abs(both$alignedTailR - both$tail)
write.table(both, file.path(folder, "crosscheck.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
print(summary(both[c("dRhat", "dBulk", "dTail", "dAlignedTail")]))
