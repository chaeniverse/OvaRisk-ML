# Call the CanRisk (BOADICEA) API to compute per-pedigree ovarian cancer lifetime risk and save to xlsx.
#
# Cleaned-up version of the original "[25-09-23] CanRisk.R".
#   - The exposed login username/password are moved to environment variables (CANRISK_USER / CANRISK_PASS).
#   - setwd / hardcoded absolute paths removed -> function arguments.
#   - The execution part (the for loop at the bottom) is turned into function-call examples (not auto-run).
#
# Input xlsx format (same as the original):
#   Sheet1 = individual variables (vars): CaseID, menarche, parity, oc_use, mht_use, BMI, height
#   Sheet2 = pedigree (df)              : the CanRisk table columns required by make_ped_vec()
#
# Usage:
#   Sys.setenv(CANRISK_USER="...", CANRISK_PASS="...")  # or .Renviron
#   source("scripts/canrisk_api.R")
#   CanRisk_pipeline(folder_path=".../", excel_path="CanRisk_Pediagree_hr.xlsx",
#                    save_path="CanRisk_Results_hr.xlsx")

library(readr); library(dplyr)
library(jsonlite); library(httr)
library(readxl); library(purrr)
library(tibble); library(glue)
library(tidyr); library(openxlsx)

CANRISK_URL <- "https://www.canrisk.org"


get_token <- function(user, pass, url = CANRISK_URL) {
  res <- POST(paste0(url, "/auth-token/"),
              encode = "json",
              body = list(username = user, password = pass))
  stop_for_status(res)          # check for 401 etc.
  content(res, "parsed")$token
}


# Read credentials from environment variables and issue a token (replaces the original hardcoded account)
get_token_from_env <- function(url = CANRISK_URL) {
  user <- Sys.getenv("CANRISK_USER")
  pass <- Sys.getenv("CANRISK_PASS")
  if (user == "" || pass == "") {
    stop("Please set environment variables CANRISK_USER / CANRISK_PASS (.Renviron recommended).")
  }
  get_token(user, pass, url)
}


call_boadicea <- function(ped, token, url = CANRISK_URL) {
  POST(paste0(url, "/ovarian/"),
       add_headers(Authorization = sprintf("Token %s", token)),
       encode = "json",
       body = list(mut_freq = "UK", cancer_rates = "UK",
                   user_id = "batch_run", pedigree_data = ped))
}


# Convert a specific CaseID from vars_tbl / pedigree_tbl into CanRisk pedigree text
make_ped_vec <- function(case_id, vars_tbl, pedigree_tbl) {
  v <- vars_tbl %>% filter(CaseID == case_id)

  header_lines <- c(
    "##CanRisk 2.0",
    glue("##menarche={v$menarche}"),
    glue("##parity={v$parity}"),
    glue("##oc_use={v$oc_use}"),
    glue("##mht_use={v$mht_use}"),
    glue("##BMI={v$BMI}"),
    glue("##height={v$height}")
  )

  table_header <- paste(
    "##FamID", "Name", "Target", "IndivID", "FathID", "MothID", "Sex",
    "MZtwin", "Dead", "Age", "Yob",
    "BC1", "BC2", "OC", "PRO", "PAN", "Ashkn",
    "BRCA1", "BRCA2", "PALB2", "ATM", "CHEK2", "BARD1",
    "RAD51D", "RAD51C", "BRIP1", "ER:PR:HER2:CK14:CK56",
    sep = "\t")

  col_order <- strsplit(sub("^##", "", table_header), "\t")[[1]]

  row_lines <- pedigree_tbl %>%
    filter(CaseID == case_id) %>%
    dplyr::select(all_of(col_order)) %>%
    mutate(across(everything(), ~replace_na(as.character(.x), "0"))) %>%
    pmap_chr(~paste(..., sep = "\t"))

  paste(c(header_lines, table_header, row_lines), collapse = "\n") |>
    paste0("\n")
}


# Single CaseID -> CanRisk call -> (age, ovarian cancer risk decimal) data.frame
CanRisk_save <- function(num_iter, vars_tbl, pedigree_tbl, token) {
  ped_vec <- make_ped_vec(num_iter, vars_tbl, pedigree_tbl)

  resp <- call_boadicea(ped_vec, token, CANRISK_URL)
  httr::stop_for_status(resp)

  json_obj <- fromJSON(content(resp, "text", encoding = "UTF-8"))
  dat <- json_obj$pedigree_result$cancer_risks[[1]]
  data.frame(dat$age, dat$`ovarian cancer risk`$decimal)
}


# Iterate over the given CaseIDs in excel_path (Sheet1=vars, Sheet2=pedigree)
# and save a result xlsx with one worksheet per Case
CanRisk_pipeline <- function(folder_path, excel_path, save_path,
                             case_ids = c(11, 12, 13, 14, 21, 22, 23, 24,
                                          31, 32, 33, 34, 41, 42, 43, 44),
                             token = get_token_from_env()) {
  vars <- read_excel(paste0(folder_path, excel_path), sheet = "Sheet1")
  df   <- read_excel(paste0(folder_path, excel_path), sheet = "Sheet2")

  wb <- createWorkbook()
  for (i in case_ids) {
    res <- tryCatch(
      CanRisk_save(i, vars, df, token),
      error = function(e) {
        message(sprintf("Case %d: failed - %s", i, conditionMessage(e)))
        NULL
      })
    if (is.null(res)) next
    addWorksheet(wb, paste0("Case", i))
    writeData(wb, paste0("Case", i), res)
  }
  saveWorkbook(wb, paste0(folder_path, save_path), overwrite = TRUE)
}


# -- Execution examples (uncomment when needed) --------------------------------
# Sys.setenv(CANRISK_USER = "your_id", CANRISK_PASS = "your_pw")
# base <- "path/to/CanRisk/"
# CanRisk_pipeline(base, "CanRisk_Pediagree_hr.xlsx",    "CanRisk_Results_hr.xlsx")
# CanRisk_pipeline(base, "CanRisk_Pediagree_nonhr.xlsx", "CanRisk_Results_nonhr.xlsx")
#
# # Batch for mother-age sensitivity (60-66):
# for (i in 60:66) {
#   CanRisk_pipeline(base,
#     excel_path = sprintf("250923_pediagree_MotherAgeIs%s.xlsx", i),
#     save_path  = sprintf("250923_CanRisk_results_MotherAgeIs%s.xlsx", i))
# }
