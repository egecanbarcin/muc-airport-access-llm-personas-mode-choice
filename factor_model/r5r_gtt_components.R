# =============================================================================
# Components of the public transport trip to MUC, for Generalised Travel Time
# TUM Project Seminar "Mobility Hub Munich International Airport", Topic 3
#
# What it does
#   For every sampled origin cell it asks r5r for the best PT trip to MUC at
#   each minute of three 60-minute departure windows on Wed 2 Dec 2026:
#     early     04:00-05:00  (passengers on flights 05-07)
#     morning   08:00-09:00  (flights 08-12, incl. the 11:00 wave)
#     afternoon 12:00-13:00  (flights 13 and later, incl. the 15:00 wave)
#   gtt_model.py weights the windows by departing passengers per flight hour
#   (FMG typical-week flight plans, data_derived_fmg/gtt_window_weights.json).
#   For each trip it keeps the parts:
#     access_time   walking from home to the first stop
#     wait_time     waiting at stops (first stop and transfers)
#     ride_time     time on board
#     transfer_time walking between stops when changing
#     egress_time   walking from the last stop to the terminal
#     n_rides       vehicles used (transfers + 1)
#     total_time    door-to-door time from the departure minute
#   From the 60 departures, gtt_model.py later finds the distinct connections
#   that arrive at MUC, their headway (-> schedule delay) and the waiting at
#   transfers.
#
# Output (all public, no FMG data):
#   factor_model/data_public/r5r_steps/gtt_origins.csv       origin cells + weights
#   factor_model/data_public/r5r_steps/gtt_chunks/<window>_###.csv  raw r5r rows
# Then run, in Terminal:  python3 factor_model/scripts/gtt_model.py
#
# Same network, same origin sample (set.seed(1)) as r5r_district_travel_times.R.
# Runtime: the script prints an estimate after the first batch (a few minutes).
# If it runs out of memory: restart R, set n_threads <- 2, Source again. Each chunk is
# saved as soon as it is done, so if R stops, just run the script again: it
# continues with the next missing chunk.
# =============================================================================

project_dir <- "~/Downloads/MUC_Airport_Project_Seminar_WiSe2026_TUM"
setwd(project_dir)
stopifnot("Project folder not found - check project_dir" = file.exists("factor_model/data_public/origins_1km_BY_BW.csv"))

# IMPORTANT: restart R first (RStudio menu Session > Restart R), then Source this script.
# The memory setting below only works if Java has not been started yet in this R session.
options(java.parameters = "-Xmx12G")
library(r5r)
library(dplyr)
rJava::.jinit()
heap_gb <- rJava::.jcall(rJava::.jcall("java/lang/Runtime", "Ljava/lang/Runtime;", "getRuntime"), "J", "maxMemory") / 1024^3
ram_gb  <- as.numeric(system("sysctl -n hw.memsize", intern = TRUE)) / 1024^3
message(sprintf("Java heap available: %.1f GB (Mac RAM %.0f GB)", heap_gb, ram_gb))
if (heap_gb < 10) stop("Java has only ", round(heap_gb, 1), " GB. Restart R (Session > Restart R) and Source the script again.")

data_path <- "factor_model/data_public/r5r"
step_dir  <- "factor_model/data_public/r5r_steps"
chunk_dir <- file.path(step_dir, "gtt_chunks"); dir.create(chunk_dir, recursive = TRUE, showWarnings = FALSE)

# Settings ---------------------------------------------------------------------
min_pop            <- 100
draws_per_district <- 40     # identical to r5r_district_travel_times.R (do not change)
cells_per_district <- 10     # sub-sample for this script (runtime); 20 or 40 = more precise, slower
window             <- 60     # departure window in minutes: one r5r search per minute
max_minutes        <- 240
chunk_size         <- 40     # origins per batch (small = less memory, saved more often)
n_threads          <- 4      # parallel searches; each one needs its own memory. Lower to 2 if it still runs out
windows <- c(early = "2026-12-02 04:00:00", morning = "2026-12-02 08:00:00", afternoon = "2026-12-02 12:00:00")

# 1. Origins: the same population-proportional draw as the main script -----------
origins <- read.csv("factor_model/data_public/origins_1km_BY_BW.csv") |>
  filter(startsWith(nuts, "DE2"), pop >= min_pop)
set.seed(1)
origins <- origins |>
  group_by(nuts) |> slice_sample(n = draws_per_district, weight_by = pop, replace = TRUE) |> ungroup() |>
  count(id, nuts, district, lon, lat, name = "w")
# Sub-sample: keep up to cells_per_district cells per district, chosen with probability ~ w.
# The weight w is kept, so district means stay population-weighted.
set.seed(2)
origins <- origins |>
  group_by(nuts) |>
  group_modify(function(g, k) if (nrow(g) <= cells_per_district) g else g[sample(nrow(g), cells_per_district, prob = g$w), ]) |>
  ungroup()
write.csv(origins |> select(id, nuts, district, w), file.path(step_dir, "gtt_origins.csv"), row.names = FALSE)
message(nrow(origins), " origin cells in ", length(unique(origins$nuts)), " districts")
destination <- data.frame(id = "MUC", lon = 11.7861, lat = 48.3538)

# 2. Network (re-uses network.dat built by the main script) ----------------------
r5r_network <- build_network(data_path = data_path, verbose = FALSE)

# 3. Expanded travel times with the trip breakdown, chunk by chunk ---------------
chunks <- split(origins, ceiling(seq_len(nrow(origins)) / chunk_size))
keep <- c("from_id", "departure_time", "access_time", "wait_time", "ride_time",
          "transfer_time", "egress_time", "n_rides", "total_time", "routes")
jobs <- expand.grid(chunk = seq_along(chunks), window = names(windows), stringsAsFactors = FALSE)
t0 <- Sys.time(); n_new <- 0
for (r in seq_len(nrow(jobs))) {
  i <- jobs$chunk[r]; win <- jobs$window[r]
  f <- file.path(chunk_dir, sprintf("%s_%03d.csv", win, i))
  if (file.exists(f)) { message(win, " chunk ", i, " already saved"); next }
  message(format(Sys.time(), "%H:%M"), "  ", win, " chunk ", i, " of ", length(chunks), "  (job ", r, " of ", nrow(jobs), ")")
  out <- expanded_travel_time_matrix(r5r_network, origins = chunks[[i]], destinations = destination,
    mode = c("WALK", "TRANSIT"), departure_datetime = as.POSIXct(windows[[win]], tz = "Europe/Berlin"),
    time_window = window, max_walk_time = 30, max_trip_duration = max_minutes, breakdown = TRUE, progress = FALSE,
    n_threads = n_threads)
  out <- as.data.frame(out)
  if (!"total_time" %in% names(out) && "total_duration" %in% names(out)) out$total_time <- out$total_duration
  write.csv(out[, intersect(keep, names(out))], f, row.names = FALSE)
  rm(out); gc(); rJava::.jcall("java/lang/System", "V", "gc")
  n_new <- n_new + 1; left <- nrow(jobs) - r
  message("   about ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")) / n_new * left), " min left")
}
stop_r5(r5r_network)
message("Done. Now run in Terminal:  python3 factor_model/scripts/gtt_model.py")
