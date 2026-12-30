# Corpus build report

Written by `python -m ingest.ingest`. The same data is in `corpus_build_report.json`.

- Built (UTC): 2026-12-29T21:10:30Z, in 4.2 s, ingest version 1.0.0
- Content SHA-256: `4cc34b2b7a79a5ebe1b5a69b13898c7e451483d0fabe4ed9f5984155ac0db4e6`
- Manifest SHA-256: `9b4041ff38781eb81ba473df3eb26a8dcea245887f5c320447d6a041b6806248`
- Publication statuses as printed on the ITU pages on 2026-12-29

## Checks

| Check | Result | Detail |
| --- | --- | --- |
| foreign_key_check | pass | 0 orphan rows |
| integrity_check | pass | ok |
| superseded_normative_edges | pass | 9 normative edges from In Force documents cite a Superseded or Withdrawn edition (need at least 2) |
| allocation_footnotes_exist | pass | 13 allocation rows; footnotes referenced but absent: none |
| fts_matches_footnotes | pass | 27 FTS rows, 27 footnotes |
| ingested_documents | pass | 20 ingested documents |

## Counts

| Table | Rows |
| --- | --- |
| rr_allocations | 13 |
| rr_footnotes | 27 |
| standards_nodes | 175 |
| standards_editions | 281 |
| citation_edges | 355 |
| term_definitions | 150 |
| ingested_documents | 20 |

## Radio Regulations 2024, Article 5, 3300-3800 MHz

- Allocation rows: 13 (Region 1: 3, Region 2: 5, Region 3: 5)
- Footnotes: 27, of which 17 have a country list
- Footnotes by conference tag: WRC-07: 1, WRC-15: 4, WRC-19: 5, WRC-23: 14, no tag: 3
- Footnote numbers: 5.149, 5.282, 5.429, 5.429A, 5.429B, 5.429C, 5.429D, 5.429E, 5.429F, 5.429G, 5.430, 5.430A, 5.431, 5.431A, 5.431B, 5.432, 5.432A, 5.432B, 5.433, 5.433A, 5.433B, 5.434, 5.434A, 5.434B, 5.435, 5.435A, 5.435B

## Standards graph

- Nodes: 175, of which 20 are parsed from a PDF (ITU-R: 7, ITU-T: 13)
- Nodes by status: External: 41, In Force: 134
- Nodes by kind: external: 41, recommendation: 91, report: 43
- Nodes by sector: External: 41, ITU-R: 80, ITU-T: 54
- Editions: 281 (In Force: 145, Superseded: 136)
- Citation edges: 355 (Informative: 237, Normative: 118); 79 have both ends parsed from a PDF
- Edges by status of the cited edition: In Force: 129, Superseded: 14, Unmatched: 2, not resolved (undated citation or no edition history): 210
- Definitions: total: 150, distinct terms: 45, documents with definitions: 13, terms defined in several documents: 28, terms with differing text: 11

## Conflicts

### SUPERSEDED_REFERENCE, normative (9)

| Source | Target | Cited edition | Edition in force | Where | Verbatim |
| --- | --- | --- | --- | --- | --- |
| ITU-R M.2012 | ITU-R M.2150 | M.2150-2 (2023-12, Superseded) | M.2150-3 (02/2026) | Annex 1, PDF page 9 | NR is not part of this Recommendation, and its description is contained in Recommendation ITU-R M.2150-2, Annex 1, § 1.1. |
| ITU-R M.2070 | ITU-R SM.329 | SM.329-10 (2003-02, Superseded) | SM.329-13 (09/2024) | Annex 2, PDF page 153 | No Band Allowed emission level Measurement bandwidth Note 1 30 MHz-1 GHz −13 dBm 100 kHz Bandwidth as in Recommendation ITU-R SM.329-10, § 4.1 2 1 GHz-13.45 GHz 1 MHz Upper frequency as in Recommendation ITU-R SM.329-10, § 2.5, Table 1 TABLE A2-8 Base station |
| ITU-R M.2101 | ITU-R Report M.2039 | M.2039-3 (2014, Superseded) | M.2039-4 (12/2025) | Annex 1, PDF page 17 | See Report ITU-R M.2039-3, note (27) to Table 2, or 3GPP TR 36.942. |
| ITU-T Y.3100 | ITU-T Y.2012 | 2006 (2006-09, Superseded) | Y.2012 (04/10) | clause 2, PDF page 7 | [ITU-T Y.2012] Recommendation ITU-T Y.2012 (2006), Functional requirements and architecture of the NGN release 1. |
| ITU-T Y.3102 | ITU-T Y.3150 | 2018 (2018-01, Superseded) | Y.3150 (09/20) | clause 2, PDF page 7 | [ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of network softwarization for IMT-2020. |
| ITU-T Y.3112 | ITU-T Y.3150 | 2018 (2018-01, Superseded) | Y.3150 (09/20) | clause 2, PDF page 7 | [ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High level technical characteristics of network softwarization for IMT-2020. |
| ITU-T Y.3151 | ITU-T G.7702 | 2018 (2018-03, Superseded) | G.7702 (04/22) | clause 2, PDF page 7 | [ITU-T G.7702] Recommendation ITU-T G.7702 (2018), Architecture for SDN control of transport networks. |
| ITU-T Y.3151 | ITU-T Y.3150 | 2018 (2018-01, Superseded) | Y.3150 (09/20) | clause 2, PDF page 7 | [ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of network softwarization for IMT-2020. |
| ITU-T Y.3152 | ITU-T Y.3150 | 2018 (2018-01, Superseded) | Y.3150 (09/20) | clause 2, PDF page 7 | [ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of network softwarization for IMT-2020. |

### Superseded editions cited informatively (5)

| Source | Target | Cited edition | Edition in force | Where | Verbatim |
| --- | --- | --- | --- | --- | --- |
| ITU-T Y.3101 | ITU-T Y.3150 | 2018 (2018-01, Superseded) | Y.3150 (09/20) | Bibliography, PDF page 22 | [b-ITU-T Y.3150] Recommendation ITU-T Y.3150 (2018), High-level technical characteristics of network softwarization for IMT-2020. |
| ITU-T Y.3101 | ITU-R M.1457 | M.1457-13 (2017-02, Superseded) | M.1457-15 (10/2020) | Bibliography, PDF page 22 | [b-ITU-R M.1457] Recommendation ITU-R M.1457-13 (2017), Detailed specifications of the terrestrial radio interfaces of International Mobile Telecommunications- 2000 (IMT-2000). |
| ITU-T Y.3101 | ITU-R M.2012 | M.2012-3 (2018-01, Superseded) | M.2012-7 (02/2026) | Bibliography, PDF page 22 | [b-ITU-R M.2012] Recommendation ITU-R M.2012-3 (2018), Detailed specifications of the terrestrial radio interfaces of International Mobile Telecommunications Advanced (IMT-Advanced). |
| ITU-T Y.3150 | ITU-T G.7702 | 2018 (2018-03, Superseded) | G.7702 (04/22) | Bibliography, PDF page 36 | [b-ITU-T G.7702] Recommendation ITU-T G.7702 (2018), Architecture for SDN control of transport networks. |
| ITU-T Y.3151 | ITU-T G.7701 | 2016 (2016-11, Superseded) | G.7701 (04/22) | Bibliography, PDF page 19 | [b-ITU-T G.7701] Recommendation ITU-T G.7701 (2016), Common control aspects. |

### VERSION_DRIFT targets (7)

| Target | Editions cited (citing documents) |
| --- | --- |
| 3GPP TS 22.261 | 2017 (ITU-T Y.3101, ITU-T Y.3112); 2018 (ITU-T Y.3107); 2019 (ITU-T Y.3106) |
| 3GPP TS 23.501 | 2017 (ITU-T Y.3112); 2018 (ITU-T Y.3104) |
| ETSI GS NFV 002 | 2013 (ITU-T Y.3102); 2014 (ITU-T Y.3150) |
| ETSI GS NFV 003 | 2014 (ITU-T Y.3101); 2020 (ITU-T Y.3150) |
| ITU-R M.2150 | M.2150-2 (ITU-R M.2012); M.2150-3 (ITU-R M.2012) |
| ITU-T Y.3011 | 2011 (ITU-T Y.3130); 2012 (ITU-T Y.3100, ITU-T Y.3101, ITU-T Y.3102, ITU-T Y.3104, ITU-T Y.3150, ITU-T Y.3152) |
| ITU-T Y.3100 | 2017 (ITU-T Y.3101, ITU-T Y.3102, ITU-T Y.3104, ITU-T Y.3106, ITU-T Y.3107, ITU-T Y.3110, ITU-T Y.3111, ITU-T Y.3112, ITU-T Y.3130, ITU-T Y.3150); 2017 Cor.1 (ITU-T Y.3151); 2018 (ITU-T Y.3152) |

### Normative references to documents without a parsed PDF (67 edges)

| Target status | Kind | Edges | Distinct targets |
| --- | --- | --- | --- |
| In Force | recommendation | 51 | 40 |
| In Force | report | 16 | 16 |

## Flagged

- Radio Regulations parser problems: 0
- Documents cited but absent from the manifest (stored with status Unknown): 0
- Manifest editions not stored (pre-published texts): 2
  - ITU-R M.2070: M.5/BL/16 (2014) (Pre-published)
  - ITU-R M.2083: M.5/BL/22 (09/2015) (Pre-published)
- Edges whose cited edition is Ambiguous or Unmatched: 2
  - ITU-T Y.3130 -> ITU-T Y.3011 (2011): Unmatched, Informative. `[b-ITU-T Y.3011] Recommendation ITU-T Y.3011 (2011), Framework of network virtualization for future networks.`
  - ITU-T Y.3152 -> ITU-T Y.3100 (2018): Unmatched, Informative. `[b-ITU-T Y.3100] Recommendation ITU-T Y.3100 (2018), Terms and definitions IMT-2020 network.`
- Source-document errors and parser notes, per document:
  - ITU-R M.2160: Annex, page 21: no 'Recommendation' or 'Report' before ITU-R M.2150; read as a Recommendation
  - ITU-T Y.3100: clause 2 [ITU-T Y.4406]: dual-numbered (ITU-T Y.4406/ITU-T Y.2016)
  - ITU-T Y.3101: Bibliography [b-ITU-T Y.4100]: dual-numbered (ITU-T Y.4100/ITU-T Y.2066)
  - ITU-T Y.3104: Bibliography [b-ITU-T Y.2016]: dual-numbered (ITU-T Y.4406/ITU-T Y.2016)
  - ITU-T Y.3106: clause 2 [ITU-T P.10]: dual-numbered (ITU-T P.10/ITU-T G.100)
  - ITU-T Y.3106: Bibliography [b-ITU-T Q.1762]: dual-numbered (ITU-T Q.1762/ITU-T Y.2802)
  - ITU-T Y.3107: clause 2 [ITU-T P.10]: dual-numbered (ITU-T P.10/ITU-T G.100)
  - ITU-T Y.3107: Bibliography [b-ITU-T Q.1762]: dual-numbered (ITU-T Q.1762/ITU-T Y.2802)
  - ITU-T Y.3111: clause 2 [ITU-R M.2083-0]: body names no sector
  - ITU-T Y.3111: Bibliography [b-ITU-T Y.110]: key and body name different documents (body: ITU-T Y.101)
  - ITU-T Y.3130: clause 2 [ITU-T Q.1762]: dual-numbered (ITU-T Q.1762/ITU-T Y.2802)
  - ITU-T Y.3130: Bibliography [b-ITU-T Q.1706]: dual-numbered (ITU-T Q.1706/ITU-T Y.2801)
  - ITU-T Y.3150: Bibliography [b-ETSI GS NFV-IFA 005]: malformed year
