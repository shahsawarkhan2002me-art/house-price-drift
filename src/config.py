from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SALES_DIR = PROCESSED / "sales"
REPORTS = ROOT / "reports"

YEARS = list(range(2015, 2026))

PPD_URL = "http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/pp-{year}.csv"
ONSPD_URL = "https://www.arcgis.com/sharing/rest/content/items/9e5a92a3cfb14dc7ad43d6ea7a7b8c7f/data"
ONSPD_ZIP = "ONSPD_AUG_2026.zip"
ONSPD_MEMBER = "Data/ONSPD_AUG_2026_UK.csv"
ONSPD_REGION_NAMES = "Documents/RGN Region names and codes EN as at 05_25.csv"
ONSPD_LAD_NAMES = "Documents/LAD Local Authority District names and codes UK as at 04_25.csv"
IMD_EN_URL = (
    "https://assets.publishing.service.gov.uk/media/5d8b3abded915d0373d3540f/"
    "File_1_-_IMD2019_Index_of_Multiple_Deprivation.xlsx"
)
IMD_EN_FILE = "IMD2019_England.xlsx"
WIMD_URL = (
    "https://www.gov.wales/sites/default/files/statistics-and-research/2022-02/"
    "welsh-index-multiple-deprivation-2019-index-and-domain-ranks-by-small-area.ods"
)
WIMD_FILE = "WIMD2019_Wales.ods"
BANK_RATE_URL = (
    "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
    "?csv.x=yes&Datefrom=01/Jan/2014&Dateto=now&SeriesCodes=IUDBEDR&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
)
BANK_RATE_FILE = "bank_rate.csv"

PPD_COLUMNS = [
    "transaction_id", "price", "date", "postcode", "property_type", "new_build", "tenure",
    "paon", "saon", "street", "locality", "town", "district", "county", "ppd_category", "record_status",
]
ADDRESS_COLUMNS = ["paon", "saon", "street", "locality", "town", "district", "county"]

PROPERTY_TYPES = ["D", "S", "T", "F"]
TENURES = ["F", "L"]
MIN_PRICE = 10_000
UPPER_QUANTILE = 0.999

ENGLAND, WALES = "E92000001", "W92000004"

# Regime start dates: first national lockdown (23 March 2020) and the year after the
# stamp duty holiday ended (30 September 2021) and Bank Rate started rising (16 December 2021).
REGIMES = [
    ("pre_covid", "2015-01-01"),
    ("covid_sdlt", "2020-03-23"),
    ("higher_rates", "2022-01-01"),
]

MIN_GEO_MATCH_RATE = 0.98
