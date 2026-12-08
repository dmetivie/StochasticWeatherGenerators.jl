# One-time conversion of the example data of the R package MSTWeatherGen (commit 08f525e) to plain CSV.
# Base R only. Usage, from this folder:
#   Rscript convert_safran.R <path to the MSTWeatherGen repository>
args <- commandArgs(trailingOnly = TRUE)
repo <- if (length(args) >= 1) args[1] else "MSTWeatherGen"
load(file.path(repo, "data", "data.rda"))         # `data`: days x cells x variables, 2011-01-01 to 2021-12-31
load(file.path(repo, "data", "coordinates.rda"))  # `coordinates`: longitude, latitude of each cell, in the order of `data`

dates <- seq(as.Date("2011-01-01"), as.Date("2021-12-31"), by = "day")
stopifnot(dim(data)[1] == length(dates), dim(data)[2] == nrow(coordinates),
          identical(dimnames(data)[[3]], c("Precipitation", "Wind", "Temp_max")), !anyNA(data))
staid <- as.integer(dimnames(data)[[2]])
D <- length(staid)
N <- length(dates)

fmt <- function(x) sprintf("%.1f", x)   # the data have one decimal
obs <- data.frame(
  DATE  = rep(format(dates, "%Y-%m-%d"), each = D),
  STAID = rep(staid, times = N),
  RR    = fmt(as.vector(t(data[, , "Precipitation"]))),
  FF    = fmt(as.vector(t(data[, , "Wind"]))),
  TX    = fmt(as.vector(t(data[, , "Temp_max"]))))
stopifnot(all(abs(as.numeric(obs$RR) - as.vector(t(data[, , 1]))) < 1e-9),
          all(abs(as.numeric(obs$FF) - as.vector(t(data[, , 2]))) < 1e-9),
          all(abs(as.numeric(obs$TX) - as.vector(t(data[, , 3]))) < 1e-9))
write.csv(obs, "safran.csv", row.names = FALSE, quote = FALSE)

stations <- data.frame(STAID = staid,
                       LON = format(coordinates$longitude, digits = 15, trim = TRUE),
                       LAT = format(coordinates$latitude, digits = 15, trim = TRUE))
write.csv(stations, "stations.csv", row.names = FALSE, quote = FALSE)
cat("wrote", nrow(obs), "rows of safran.csv and", nrow(stations), "rows of stations.csv\n")
