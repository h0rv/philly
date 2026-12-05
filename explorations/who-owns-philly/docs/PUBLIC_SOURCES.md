# Sources for the ownership and housing comparisons

## Private holdings and assessed value

We started with the names and numbered property locations on the [Philadelphia assessment roll](https://cityofphiladelphia.github.io/carto-api-explorer/#opa_properties_public). We checked both owner lines for public bodies, institutions and names we could not identify. We used the [IRS list of exempt organizations in Pennsylvania](https://www.irs.gov/charities-non-profits/exempt-organizations-business-master-file-extract-eo-bmf) to flag names, not to certify that a property was tax exempt. If an account failed the screen, we withheld the whole group from the private rankings. Passing the screen does not prove that a company is privately held for profit.

We counted a numbered street address once within each group, without apartment or suite labels. Different groups can have accounts at the same street address. For the value ranking we summed each account's own assessment and kept accounts assessed at zero. We used the stored group name to break ties. We ranked the groups again using only single-family, multifamily and apartment accounts for the housing comparison. When we excluded the most expensive sites, we removed every account at each excluded address before ranking the groups again. Assessed value is neither sale price nor equity after debt.

## Mail and neighborhood estimates

We used the destination on the tax bill, not the property street, to classify mail. We kept unresolved destinations in the account totals rather than assuming they were domestic or foreign. We used only accounts with a known assessment when calculating shares of assessed dollars. A mailing address does not tell us where the owner lives, their citizenship or where their financing came from.

For renter share and income we used the Census Bureau's [American Community Survey tables](https://www.census.gov/programs-surveys/acs/data.html). We estimated neighborhood counts by distributing each tract's counts according to the housing units in its [Census blocks](https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Census2020/MapServer/10). These are our neighborhood estimates, not published Census neighborhood figures. They describe residents of the area, not the people who received tax bills.

## Complaints and inspections

We selected groups using their complaint counts in the earlier year. We included accounts with no matched report. For groups tied at the cutoff, we counted the same fraction of each group's accounts and reports toward the top group. Only then did we count the following year's reports. A report is not a count of tenants or a finding that a violation occurred.

For the separate inspection comparison, we kept reports after a verified deed and compared similar properties and complaints. We matched [City investigations](https://cityofphiladelphia.github.io/carto-api-explorer/#case_investigations) and [citations](https://cityofphiladelphia.github.io/carto-api-explorer/#violations) by case, property account and street. We did not assign an inspection because it was nearby. The [City's complaint dictionary](https://metadata.phila.gov/#home/datasetdetails/5543ca6d5c4ae4cd66d3ff52/representationdetails/5e5d50e0fbc9650019b56025/) explains why private requests lack public ticket IDs. No matched citation does not mean the complaint was unfounded.

## Housing tax breaks and public land sales

We compared positive Homestead reductions with residential rental licenses on the same assessment account. We checked license dates and, for the closest matches, compared the title on the deed with the licensee. Under the City's [Homestead rules](https://www.phila.gov/services/payments-assistance-taxes/taxes/property-and-real-estate-taxes/get-real-estate-tax-relief/get-the-homestead-exemption/) and [rental license rules](https://www.phila.gov/services/permits-violations-licenses/get-a-license/business-licenses/rental-and-property/get-a-rental-license/), an owner may live in part of a property and rent another part. A match does not establish an improper exemption or a tax loss.

For resales by recipients of public land, we counted a Turn the Key closing only when the City's Turn the Key settlement register matched a unique property address and the settlement date matched the signing date on the resale deed. Project approval, program eligibility or a similar sale price does not establish a closing. Sales outside the dates covered by the register cannot be ruled in or out using that register alone.

## Assessment and map replay

In the separately held research checkout, start in `explorations/who-owns-philly` with the original files and locked environment in place. Run `uv run --locked --offline python -m who_owns_philly.wave8_snapshot` to verify the assessment and map archive against its inventories. The [reader's archive list](https://philly.horv.co/explorations/who-owns-philly/#reproduce) gives the original local paths and checksums. The [map instructions](METHODOLOGY.md#open-the-original-property-map) explain how to open the address lookup in that checkout.
