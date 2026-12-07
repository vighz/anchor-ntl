library(blackmarbler)
library(geodata)
library(sf)
library(terra)
library(stars)
library(ggplot2)
library(tidyterra)
library(lubridate)
library(stringr)
library(dplyr)
library(purrr)

# Change as necessary
# NASA Earthdata Login credentials are read from the environment and are never written in
# this file. Before running, export them in the shell:
#   export EARTHDATA_USER=<your Earthdata username>
#   export EARTHDATA_PASS=<your Earthdata password>
# or put the same two NAME=value lines (without 'export') in ~/.Renviron.
# (free account: register at https://urs.earthdata.nasa.gov)
earthdata_user <- Sys.getenv("EARTHDATA_USER")
earthdata_pass <- Sys.getenv("EARTHDATA_PASS")
if (!nzchar(earthdata_user) || !nzchar(earthdata_pass)) {
  stop("Set EARTHDATA_USER and EARTHDATA_PASS (NASA Earthdata Login) before running this script.")
}
bearer <- get_nasa_token(
  username = earthdata_user,
  password = earthdata_pass
)

tmp_dir <- "<TMP_DIR>"
if (!dir.exists(tmp_dir)) {
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
}
Sys.setenv(TMPDIR = tmp_dir)  # redirect R’s tempdir() here

download_nighttime_data <- function(country, coords, product_id, bearer, dirname_base, city, variables) {
  
  # Crop ROI using bounding box
  bbox = st_bbox(coords)
  roi_sf <- gadm(
    country = country,
    level = 2,
    path = "./data/"
  ) |> st_as_sf() %>% st_crop(bbox)
  
  # Loop through each variable
  for (variable in variables) {
    cat("\n===== Processing variable:", variable, "=====\n")
    
    for (year in seq(2012, 2025)) {
      # Define base directory for the year and subpaths
      year_dir <- file.path(dirname_base, as.character(city), as.character(year))
      file_dir <- file.path(year_dir, as.character(variable))
      missing_file <- file.path(year_dir, paste0("missing_dates", year, ".txt"))
      h5_dir <- file.path(dirname_base, "h5_tiles", as.character(year))
      
      if (!dir.exists(year_dir)) {
        # --- First-run logic: create missing_dates with full year download ---
        current_date <- ymd(paste0(year, "-01-01"))
        end_date <- ymd(paste0(year, "-12-31"))
        if (year == 2025) end_date <- ymd(paste0(year, "-01-31"))
        
        # Create directories for year and tiles
        if (!dir.exists(file_dir)) dir.create(file_dir, recursive = TRUE)
        if (!dir.exists(h5_dir)) dir.create(h5_dir, recursive = TRUE)
        
        missing_dates <- character()
        cat("=== Starting download for year", year, "for variable", variable, "===\n")
        cat("File directory:", file_dir, "\n")
        cat("H5 directory:", h5_dir, "\n")
        cat("Date range:", as.character(current_date), "to", as.character(end_date), "\n\n")
        
        while (current_date <= end_date) {
          cat("Processing date:", as.character(current_date), "\n")
          download_result <- "retry"
          while (download_result == "retry") {
            download_result <- tryCatch(
              {
                blackmarbler::bm_raster(
                  roi_sf                = roi_sf,
                  product_id            = product_id,
                  date                  = current_date,
                  bearer                = bearer,
                  file_dir              = file_dir,
                  file_skip_if_exists   = TRUE,
                  file_return_null      = FALSE,
                  output_location_type  = "file",
                  h5_dir                = h5_dir,
                  check_all_tiles_exist = FALSE,
                  variable              = variable
                )
                cat("SUCCESS: Downloaded data for", as.character(current_date), "\n")
                "success"
              },
              error = function(e) {
                msg <- e$message
                cat("ERROR for", as.character(current_date), ":", msg, "\n")
                if (grepl("mosaic.*missing.*missing", msg, ignore.case = TRUE) || grepl("404", msg, ignore.case = TRUE)) {
                  cat("Data not available for", as.character(current_date), ". Skipping...\n")
                  missing_dates <<- c(missing_dates, as.character(current_date))
                  cat("Added to missing_dates. Total missing:", length(missing_dates), "\n")
                  return("skip")
                } else {
                  cat("Retrying in .1 seconds...\n")
                  Sys.sleep(.1)
                  return("retry")
                }
              }
            )
            cat("Download result:", download_result, "\n")
          }
          cat("Finished processing date:", as.character(current_date), "\n")
          current_date <- current_date + days(1)
          Sys.sleep(.1)
        }
        
        # Save missing dates
        closeAllConnections()
        gc(verbose = FALSE)
        writeLines(missing_dates, con = missing_file)
        cat("\nMissing dates saved to:", missing_file, "\n")
      } else {
        # --- Subsequent-run logic: use existing skip-list ---
        # If full-variable directory exists, skip year
        if (dir.exists(file_dir)) {
          cat("Year", year, "already has", file_dir, "- skipping entire year for variable", variable, "\n\n")
          next
        }
        dir.create(file_dir, recursive = TRUE, showWarnings = FALSE)
        dir.create(h5_dir, recursive = TRUE, showWarnings = FALSE)
        
        # Load skip-list if present
        if (file.exists(missing_file)) {
          raw <- readLines(missing_file, warn = FALSE)
          raw <- raw[nzchar(raw)]
          skips <- as.Date(raw, format = "%Y-%m-%d")
          if (any(is.na(skips))) {
            warning("Malformed lines in skip-file for ", year, ": ", paste(raw[is.na(skips)], collapse = ", "))
          }
          skip_dates <- na.omit(skips)
          cat("Year", year, ": loaded", length(skip_dates), "dates to skip for variable", variable, "\n")
        } else {
          skip_dates <- as.Date(character(0))
          cat("Year", year, ": no skip-file, will attempt all dates for variable", variable, "\n")
        }
        
        # Set up date range
        current_date <- ymd(paste0(year, "-01-01"))
        end_date <- ymd(paste0(year, "-12-31"))
        if (year == 2025) end_date <- ymd(paste0(year, "-01-31"))
        
        cat("=== Starting download for year", year, "for variable", variable, "===\n")
        cat(" File directory:", file_dir, "\n")
        cat("  H5 directory:", h5_dir, "\n")
        cat("  Date range:", as.character(current_date), "to", as.character(end_date), "\n\n")
        
        while (current_date <= end_date) {
          cat("Processing date:", as.character(current_date), "\n")
          download_result <- "retry"
          while (download_result == "retry") {
            download_result <- tryCatch(
              {
                blackmarbler::bm_raster(
                  roi_sf                = roi_sf,
                  product_id            = product_id,
                  date                  = current_date,
                  bearer                = bearer,
                  file_dir              = file_dir,
                  file_skip_if_exists   = TRUE,
                  file_return_null      = FALSE,
                  output_location_type  = "file",
                  h5_dir                = h5_dir,
                  check_all_tiles_exist = FALSE,
                  variable              = variable
                )
                cat(" SUCCESS\n")
                "success"
              },
              error = function(e) {
                msg <- e$message
                cat(" ERROR:", msg, "\n")
                if (current_date %in% skip_dates) {
                  cat("  → already in skip list, skipping\n")
                  return("skip")
                } else {
                  cat("  → retrying in 0.1s…\n")
                  Sys.sleep(0.1)
                  return("retry")
                }
              }
            )
          }
          current_date <- current_date + days(1)
        }
      }
    }
  }
}

# Change as necessary
dirname_base <- "<NTL_ROOT>/"
product_id <- "VNP46A2"
variables <- c("DNB_BRDF-Corrected_NTL", "Gap_Filled_DNB_BRDF-Corrected_NTL", "Latest_High_Quality_Retrieval", "Mandatory_Quality_Flag")
country = "USA"
city = "Columbus"
coords = c(
  xmin = -83 - 7/15,
  ymin = 40 - 7/15,
  xmax = -83 + 7/15,
  ymax = 40 + 7/15
) 

# Example usage:
download_nighttime_data(
  country,
  coords,
  product_id,
  bearer,
  dirname_base,
  city,
  variables
)
