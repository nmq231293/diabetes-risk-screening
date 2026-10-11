## 2026-10-11: Ingestion column check
- Codebook USCODE24_LLCP_082125.HTML lists 297 variables; the XPT has 301 columns; 457,670 rows match.
- 5 columns are in the XPT but not in the codebook (HPVDSHT, ICFQSTVR, RCSGEND1, RCSXBRTH, USEMRJN4); 1 codebook variable (RCSBORG1) is not in the XPT.
- The earlier figure of 345 variables is not supported by either source.
- Decision: validate row count and required columns instead of a fixed column count.