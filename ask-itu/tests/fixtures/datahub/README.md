# DataHub fixtures

Recorded on 2026-12-29 with `User-Agent: one-itu-gateway-research/0.1`, no other special headers.

Important: the ITU DataHub API returned HTTP 403 on every request, so there is no recorded ITU DataHub success response here.
The success fixtures come from the World Bank Data360 API, dataset `ITU_DH`, which republishes ITU DataHub country data.

There are 3 folders.

| Folder | Source | Status |
|---|---|---|
| `itu_live/` | `api.datahub.itu.int` and `datahub.itu.int`, called by this project | Real, recorded. All 403. |
| `itu_third_party_unverified/` | API Evangelist's description of the ITU API (apis.io), dated 2026-07 | UNVERIFIED. Not recorded by this project. |
| `worldbank_data360/` | `data360api.worldbank.org`, called by this project | Real, recorded. |

## File format

Every file in `itu_live/` and `worldbank_data360/` is one envelope:

```json
{
  "request": {"method": "GET", "url": "...", "json_body": null},
  "status": 200,
  "content_type": "application/json",
  "recorded_utc": "2026-12-29T20:07:32Z",
  "body_json": {},
  "_trimmed": ["value: kept first 5 of 1000 rows returned"]
}
```

- `body_json` holds the parsed body. `body_text` replaces it when the body was not valid JSON.
- `_trimmed` appears only when the file was shortened. The structure of each kept record is unchanged.
- `itu_live/` files also carry `response_headers`.

## itu_live/ (3 files)

| File | Request | Result |
|---|---|---|
| `api_403_dictionaries_getcategories.json` | `GET https://api.datahub.itu.int/v2/dictionaries/getcategories` | 403, `application/json`, `{"message":"Forbidden"}`, header `x-amzn-errortype: ForbiddenException` |
| `api_403_data_bycode_11624_byiso_KEN.json` | `GET https://api.datahub.itu.int/v2/data/bycode/11624/byiso/KEN` | Same 403 |
| `frontend_403_cloudfront_request_blocked.json` | `GET https://datahub.itu.int/` | 403, `text/html`, CloudFront page "Request blocked" |

## itu_third_party_unverified/ (1 file)

| File | Content |
|---|---|
| `apisio_observed_contract_2026-07.json` | 12 ITU DataHub operations with example payloads and 12 schemas, copied from `https://artifacts.apis.io/itu/openapi/itu-{data,indicators,reference,methodology,idi}-api-openapi.yml` |

Do not treat this file as a recorded response. Use it only as a guide if the ITU API becomes reachable.

## worldbank_data360/ (53 files)

Base URL: `https://data360api.worldbank.org`. All `GET /data360/data` requests carry `DATABASE_ID=ITU_DH`.

### Catalog, search, metadata

| File | Request |
|---|---|
| `indicators_list_itu_dh.json` | `GET /data360/indicators?datasetId=ITU_DH` |
| `catalog_itu_dh_gateway_query.json` | `POST /data360/metadata` with the exact query the gateway sends: the filter above, `$select` extended with `series_description/license` and `series_description/version_statement`, `$top=100`. Untrimmed (39 indicators, every topic). Recorded 2026-12-29 |
| `catalog_itu_dh_39_indicators.json` | `POST /data360/metadata`, filter `series_description/database_id eq 'ITU_DH' and type eq 'indicator'`, with `$select` and `$top=100` |
| `search_individuals_using_the_internet.json` | `POST /data360/searchv2`, search "individuals using the internet", filter on `ITU_DH` |
| `search_4g_coverage.json` | `POST /data360/searchv2`, search "4G coverage" |
| `search_no_match.json` | `POST /data360/searchv2`, search "zzzxqwv" (0 results) |
| `metadata_IT_NET_USER.json` | `POST /data360/metadata`, filter `series_description/idno eq 'IT_NET_USER'` |
| `metadata_IT_CEL_SETS.json`, `metadata_ACT_MOB_SB.json`, `metadata_IT_NET_BBND.json`, `metadata_MOB_COV_4G.json`, `metadata_MOB_COV_5G.json` | Same request, one indicator each, plus `and series_description/database_id eq 'ITU_DH'` |
| `disaggregation_IT_NET_USER.json`, `disaggregation_IT_CEL_SETS.json` | `GET /data360/disaggregation?datasetId=ITU_DH&indicatorId=...` |

### Series for Kenya and Morocco

| File | Query parameters after `DATABASE_ID=ITU_DH` |
|---|---|
| `series_IT_NET_USER_KEN_totals.json`, `series_IT_NET_USER_MAR_totals.json` | `INDICATOR=IT_NET_USER&REF_AREA=...&SEX=_T&AGE=_T&URBANISATION=_T` |
| `series_IT_NET_USER_KEN_all_disaggregations.json` | `INDICATOR=IT_NET_USER&REF_AREA=KEN` (49 rows: totals plus sex, age, urban/rural) |
| `series_IT_CEL_SETS_{KEN,MAR}.json` | `INDICATOR=IT_CEL_SETS&REF_AREA=...` (2 units per year) |
| `series_ACT_MOB_SB_{KEN,MAR}.json` | `INDICATOR=ACT_MOB_SB&REF_AREA=...` (2 units per year) |
| `series_IT_NET_BBND_{KEN,MAR}.json` | `INDICATOR=IT_NET_BBND&REF_AREA=...` (2 units per year) |
| `series_MOB_COV_4G_{KEN,MAR}.json` | `INDICATOR=MOB_COV_4G&REF_AREA=...` |
| `series_MOB_COV_5G_{KEN,MAR}.json` | `INDICATOR=MOB_COV_5G&REF_AREA=...` (Kenya ends 2024, Morocco ends 2023) |
| `series_unit_filter_per100_KEN.json` | `INDICATOR=IT_CEL_SETS&REF_AREA=KEN&UNIT_MEASURE=SB_10P2_HB&timePeriodFrom=2020` |
| `series_time_range_from_and_to.json` | `INDICATOR=MOB_COV_4G&REF_AREA=KEN&timePeriodFrom=2020&timePeriodTo=2030` |
| `series_time_period_exact_2023.json` | `INDICATOR=MOB_COV_4G&REF_AREA=KEN&TIME_PERIOD=2023` |
| `series_multi_country_KEN_MAR_2022_2024.json` | `INDICATOR=IT_NET_USER&REF_AREA=KEN,MAR&SEX=_T&AGE=_T&URBANISATION=_T&timePeriodFrom=2022&timePeriodTo=2024` |
| `series_multi_indicator_4G_5G_KEN.json` | `INDICATOR=MOB_COV_4G,MOB_COV_5G&REF_AREA=KEN&timePeriodFrom=2022` |
| `compare_KEN_MAR_3_indicators_2020_2030.json` | `INDICATOR=IT_NET_USER,IT_CEL_SETS,MOB_COV_5G&REF_AREA=KEN,MAR&timePeriodFrom=2020&timePeriodTo=2030` (55 rows, contains a latest-year mismatch for 5G) |
| `paging_all_countries_skip0.json`, `paging_all_countries_skip1000.json` | `INDICATOR=MOB_COV_4G` without and with `skip=1000` (count 2297, 1000 rows per page, trimmed to 5 rows) |
| `portal_latest_IT_NET_USER_KEN_bom_crlf.json` | `GET /data360/portal/v1/data?database_id=ITU_DH&indicator_id=IT_NET_USER&isLatestData=true&filters=[{"filterColumn":"REF_AREA","filterValue":"KEN"}]` (body starts with a byte order mark) |

### Quirks (HTTP 200, but not what the request asked for)

| File | Request | Observed |
|---|---|---|
| `quirk_time_from_without_to_is_ignored.json` | `timePeriodFrom=2020` alone | All years returned (2014 to 2024) |
| `quirk_time_to_without_from_is_ignored.json` | `timePeriodTo=2016` alone | All years returned |
| `quirk_malformed_time_filter_is_ignored.json` | `timePeriodFrom=notayear` | All rows returned (count 49, trimmed to 3) |
| `quirk_sex_total_filter_drops_indicators_coded_Z.json` | `INDICATOR=IT_NET_USER,IT_CEL_SETS&SEX=_T` | Only `IT_NET_USER` rows: `IT_CEL_SETS` uses `SEX=_Z` |
| `quirk_lowercase_country_code.json` | `REF_AREA=ken` | Same 4 rows as `KEN` |
| `quirk_metadata_empty_body_returns_everything.json` | `POST /data360/metadata` with body `{}` | 11464 documents matched (trimmed to 1) |

### Failures

| File | Request | Observed |
|---|---|---|
| `error_unknown_indicator_200_empty.json` | `INDICATOR=NOT_A_REAL_CODE&REF_AREA=KEN` | 200, `{"count":0,"value":[]}` |
| `error_unknown_country_200_empty.json` | `INDICATOR=IT_NET_USER&REF_AREA=ZZZ` | 200, `{"count":0,"value":[]}` |
| `error_unknown_database_417.json` | `DATABASE_ID=NOT_A_DB` | 417, JSON `{"code":"EA500001","message":"Data retrieval failed. Refer to logs for details."}` |
| `error_unsupported_dimension_417.json` | `EV_CRITERIA=X` on `ITU_DH` | 417, same JSON body |
| `error_missing_database_id_400_problem_json.json` | No `DATABASE_ID` | 400, `application/problem+json` |
| `error_malformed_skip_400_problem_json.json` | `skip=abc` | 400, `application/problem+json` |
| `error_metadata_malformed_odata_417.json` | `POST /data360/metadata` with `eqq` in the filter | 417, JSON `{"code":"417","message":"The remote server returned an error: (400) Bad Request."}` |
| `error_metadata_unknown_indicator_200_empty.json` | `POST /data360/metadata` for `NOT_A_REAL_CODE` | 200, `@odata.count` 0 |
| `error_search_bad_filter_400.json` | `POST /data360/searchv2` with an unknown filter field | 400, JSON `{"error":{"code":"","message":"Invalid expression: ..."}}` |
| `error_indicators_unknown_dataset_417.json` | `GET /data360/indicators?datasetId=NOT_A_DB` | 417, JSON |
| `error_unknown_path_404_empty_body.json` | `GET /data360/nope` | 404, empty body, no content type |

## Licence

ITU DataHub data is licensed CC BY-NC-SA 3.0 IGO (stated in the Data360 metadata for each indicator).
