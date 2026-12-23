library(rgbif)
library(dplyr)
library(CoordinateCleaner)
library(lubridate)

root <- Sys.getenv("SDM_ROOT", ".")
folder <- file.path(root, "data", "gbif")
dir.create(folder, recursive = TRUE, showWarnings = FALSE)
output <- file.path(folder, "occurrences.csv")
if (file.exists(output)) stop("Choose a fresh SDM_ROOT to preserve ", output)
args <- commandArgs(trailingOnly = TRUE)

if (length(args) == 0) {
  credentials <- c("GBIF_USER", "GBIF_PWD", "GBIF_EMAIL")
  missing <- credentials[!nzchar(Sys.getenv(credentials))]
  if (length(missing)) stop("Set these environment variables: ", paste(missing, collapse = ", "))
  backbone <- "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"
  taxon <- name_backbone(name = "Tracheophyta", rank = "phylum", checklistKey = backbone)
  stopifnot(identical(taxon$matchType, "EXACT"), length(taxon$usageKey) == 1, !is.na(taxon$usageKey))
  request <- occ_download(
    pred("taxonKey", taxon$usageKey, checklistKey = backbone),
    pred("country", "NO"),
    pred("hasCoordinate", TRUE),
    pred("occurrenceStatus", "PRESENT"),
    pred_gte("year", 1991), pred_lte("year", 2018),
    format = "SIMPLE_CSV", checklistKey = backbone
  )
  key <- as.character(request)
  message("GBIF download key: ", key)
} else {
  stopifnot(length(args) == 1)
  key <- args[[1]]
}

metadata <- occ_download_wait(key)
stopifnot(metadata$status == "SUCCEEDED", length(metadata$doi) == 1, nzchar(metadata$doi))
writeLines(c(key, metadata$doi), file.path(folder, "citation.txt"))
archive <- occ_download_get(key, path = folder, overwrite = FALSE)
columns <- c("species", "decimalLongitude", "decimalLatitude", "eventDate", "countryCode", "occurrenceStatus")
records <- occ_download_import(archive, path = folder, select = columns) |>
  filter(
    countryCode == "NO", occurrenceStatus == "PRESENT",
    !is.na(species), species != "", !is.na(eventDate),
    is.finite(decimalLongitude), between(decimalLongitude, -180, 180),
    is.finite(decimalLatitude), between(decimalLatitude, -90, 90)
  ) |>
  mutate(year = year(as_date(eventDate))) |>
  filter(between(year, 1991, 2018)) |>
  distinct(species, decimalLongitude, decimalLatitude, year, .keep_all = TRUE)

clean <- clean_coordinates(
  x = as.data.frame(records), lon = "decimalLongitude", lat = "decimalLatitude",
  species = "species",
  tests = c("capitals", "centroids", "equal", "gbif", "institutions", "seas", "zeros"),
  value = "clean"
)
stopifnot(nrow(clean) > 0)
write.csv(clean, output, row.names = FALSE, fileEncoding = "UTF-8")
message(nrow(clean), " records retained. Cite https://doi.org/", metadata$doi)
