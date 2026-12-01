# =============================================================================
# Public transport and car travel times to MUC per district (r5r)
# TUM Project Seminar "Mobility Hub Munich International Airport", Topic 3
#
# Output: factor_model/data_public/district_travel_times.csv
#         columns: nuts, tt_pt, tt_car, tt_pt_early, n_rides
#         The factor model (estimate_factor_model.py) picks this file up
#         automatically and adds the PT/car time ratio as a factor.
#
# Uses only public data:
#   - origins_1km_BY_BW.csv (Zensus 2022 population, 1 km cells), already in
#     factor_model/data_public/
#   - OSM street network for Bavaria (.osm.pbf) from Geofabrik:
#       https://download.geofabrik.de/europe/germany/bayern-latest.osm.pbf
#   - GTFS timetable (.zip) with S-Bahn, regional trains and buses:
#       https://gtfs.de/en/feeds/  local transit (nv) + regional rail (rv) + long-distance rail (fv),
#       saved as gtfs_local_transit.zip, gtfs_regional_rail.zip, gtfs_long_distance.zip
#     Note the feed's validity dates and pick a departure date inside them.
# Put the .osm.pbf and the GTFS .zip together in factor_model/data_public/r5r/
#
# Once: install.packages(c("r5r", "rJavaEnv", "dplyr", "data.table"))
#       rJavaEnv::java_quick_install(version = 21)
# Run from the project folder (set it as working directory in RStudio).
# =============================================================================

# Project folder: change this line if the folder is somewhere else on your Mac
project_dir <- "~/Downloads/MUC_Airport_Project_Seminar_WiSe2026_TUM"
setwd(project_dir)
stopifnot("Project folder not found - check project_dir" = file.exists("factor_model/data_public/origins_1km_BY_BW.csv"))

options(java.parameters = "-Xmx12G")   # all of Bavaria needs ~12-16 GB; lower = use fewer cells
library(r5r)
library(dplyr)

data_path <- "factor_model/data_public/r5r"
out_file  <- "factor_model/data_public/district_travel_times.csv"

# Settings ---------------------------------------------------------------------
min_pop   <- 100        # use 1 km cells with >= 100 inhabitants (94% of Bavaria's population)
draws_per_district <- 40  # sample 40 cells per district with probability proportional to population
                          # (about 3,000 distinct origins instead of 16,571; unbiased for the district mean)
max_minutes <- 240       # ignore door-to-door trips longer than 4 hours (cells beyond count as 240)
window      <- 30        # departure window in minutes (median over 30 one-minute departures)
dep_day   <- as.POSIXct("2026-12-02 07:00:00", tz = "Europe/Berlin")   # Tue-Thu inside the GTFS validity
dep_early <- as.POSIXct("2026-12-02 04:00:00", tz = "Europe/Berlin")   # first flight wave

# 1. Origins and destination ----------------------------------------------------
origins <- read.csv("factor_model/data_public/origins_1km_BY_BW.csv") |>
  filter(startsWith(nuts, "DE2"), pop >= min_pop)        # Bavaria only (matches the OSM file)
set.seed(1)
origins <- origins |>
  group_by(nuts) |> slice_sample(n = draws_per_district, weight_by = pop, replace = TRUE) |> ungroup() |>
  count(id, nuts, district, lon, lat, name = "w")         # w = how often a cell was drawn = its weight
message(nrow(origins), " origin cells in ", length(unique(origins$nuts)), " districts")
destination <- data.frame(id = "MUC", lon = 11.7861, lat = 48.3538)

# 2. Network (first run takes several minutes; delete network.dat after changing the GTFS files) ----------------------------------
r5r_network <- build_network(data_path = data_path, verbose = FALSE)

# 3. Travel times ----------------------------------------------------------------
# Each result is saved to factor_model/data_public/r5r_steps/ as soon as it is done.
# If the script stops (e.g. memory), just run it again: finished steps are read back from disk.
# Results left in R's memory from an earlier run are deliberately NOT reused (they may be outdated).
rm(list = intersect(ls(), c("tt_pt", "tt_early", "tt_car", "rides")))
step_dir <- "factor_model/data_public/r5r_steps"; dir.create(step_dir, showWarnings = FALSE)
cached <- function(name, compute) {
  f <- file.path(step_dir, paste0(name, ".csv"))
  if (file.exists(f)) { message("Using saved step: ", name); return(read.csv(f)) }
  x <- compute(); write.csv(x, f, row.names = FALSE); gc(); x
}

pt <- function(when) travel_time_matrix(r5r_network, origins = origins, destinations = destination,
  mode = c("WALK", "TRANSIT"), departure_datetime = when, time_window = window, percentiles = 50,
  max_walk_time = 30, max_trip_duration = max_minutes, progress = TRUE)

tt_pt    <- cached("tt_pt",    function() pt(dep_day)   |> rename(tt_pt = travel_time_p50))
tt_early <- cached("tt_early", function() pt(dep_early) |> rename(tt_pt_early = travel_time_p50))

# Car: routed FROM the airport to all origin cells (one search instead of 2,845; uses little memory).
# Free-flow car times are practically the same in both directions.
tt_car <- cached("tt_car", function()
  travel_time_matrix(r5r_network, origins = destination, destinations = origins,
    mode = "CAR", departure_datetime = dep_day, max_trip_duration = max_minutes) |>
  transmute(from_id = to_id, tt_car = travel_time_p50))

# Number of vehicles used (transfers + 1), in chunks of 300 origins to limit memory
rides <- cached("rides", function() {
  chunks <- split(origins, ceiling(seq_len(nrow(origins)) / 300))
  bind_rows(lapply(seq_along(chunks), function(i) {
    message("rides chunk ", i, " of ", length(chunks))
    out <- expanded_travel_time_matrix(r5r_network, origins = chunks[[i]], destinations = destination,
      mode = c("WALK", "TRANSIT"), departure_datetime = dep_day, time_window = 10,
      max_walk_time = 30, max_trip_duration = max_minutes, breakdown = TRUE) |>
      group_by(from_id) |> summarise(n_rides = median(n_rides, na.rm = TRUE), .groups = "drop")
    gc(); out
  }))
})

# 4. Population-weighted average per district (weights from the population-proportional sample) ------------------------------------
cells <- origins |>
  left_join(tt_pt    |> select(from_id, tt_pt),       by = c("id" = "from_id")) |>
  left_join(tt_early |> select(from_id, tt_pt_early), by = c("id" = "from_id")) |>
  left_join(tt_car   |> select(from_id, tt_car),      by = c("id" = "from_id")) |>
  left_join(rides,                                    by = c("id" = "from_id"))

# Cells that cannot reach MUC within max_minutes are missing in r5r's output.
# They are set to max_minutes (a lower bound: "at least 4 hours") so far-away districts are not
# made to look better connected; share_cells_no_pt reports how many cells this concerns.
cap <- function(x) ifelse(is.na(x), max_minutes, x)
district <- cells |>
  group_by(nuts) |>
  summarise(share_cells_no_pt = weighted.mean(is.na(tt_pt), w),
            tt_pt       = weighted.mean(cap(tt_pt),       w),
            tt_pt_early = weighted.mean(cap(tt_pt_early), w),
            tt_car      = weighted.mean(tt_car,           w, na.rm = TRUE),
            n_rides     = weighted.mean(n_rides,          w, na.rm = TRUE),
            .groups = "drop")

print(district, n = 100)   # check: tt_pt for München city should be roughly 40-50 min
write.csv(district, out_file, row.names = FALSE)
stop_r5(r5r_network)
