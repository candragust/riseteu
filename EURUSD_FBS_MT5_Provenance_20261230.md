# EURUSD FBS MT5 Export Provenance

Export audit date: 2026-12-30  
Platform: FBS MetaTrader 5  
Server: `FBS-Real`  
Symbol: `EURUSD`

## Export configuration

- Price basis: `BID` (`SYMBOL_CHART_MODE=BID`). The exported OHLC bars are Bid-based; Ask and Mid bars were not exported.
- Symbol precision: 5 digits.
- Timeframes: H4 and D1.
- Requested interval: 2018-01-01 00:00 through 2025-10-17 00:00, inclusive in the export script.
- CSV columns: `datetime`, `Open`, `High`, `Low`, `Close` (tab-separated).
- Timestamp meaning: MT5 candle open time, recorded as platform/server time without a timezone suffix or UTC conversion.

## Re-export audit

| File | Rows | First timestamp | Last timestamp | Comparison with original |
|---|---:|---|---|---|
| `EURUSD_H4_reexport_20261230.csv` | 12,134 | 2018.01.02 00:00 | 2025.10.17 00:00 | All 12,128 original timestamps and OHLC values match; 6 additional H4 bars are present. |
| `EURUSD_D1_reexport_20261230.csv` | 2,024 | 2018.01.02 00:00 | 2025.10.17 00:00 | All 2,023 original timestamps and OHLC values match; 1 additional D1 bar is present. |

The original files ended at `2025.10.16 00:00`. The re-export includes the next timestamp because the requested end was `2025.10.17 00:00`. No common timestamp had a differing OHLC value.

## Timezone and DST handling

The MT5 export recorded server time `2026.12.30 05:40:16` and computer GMT time `2026.12.30 03:40:16`, an observed server-minus-GMT offset of UTC+2 at export time. This is a point-in-time observation and does not establish historical offsets for the candles in the files.

FBS publishes MetaTrader server time as EET: UTC+2 during winter and UTC+3 during daylight saving time. FBS describes the DST transitions as the last Sunday in March and the last Sunday in October, at 01:00 GMT. Since the CSV contains no per-row UTC offset, retain the original platform timestamps and describe them as FBS/MT5 server time. Do not apply a single fixed UTC conversion across the full historical series without independently establishing the historical server offset schedule.

Reference: [FBS trading hours](https://fbs.com/trading/trading-hours?lang=en).

## Artifacts

- `EURUSD_H4_reexport_20261230.csv`
- `EURUSD_D1_reexport_20261230.csv`
- `EURUSD_reexport_20261230_metadata.txt` (metadata emitted by MT5)
- `mt5_export_eurusd_audit.mq5` (export script)

SHA-256:

- H4: `447F9AF2827D42B351FB9088B93D7011540B137B3FFB0B91B0E84D301F6A2881`
- D1: `0E92AAF32AF550CEDF799BBE91B21CB9D283EE0B455B1E7AFB628E34D72FB441`

## Manuscript alignment

The previous source CSVs ended on 2025-10-16, while the manuscript draft states an end date of 2025-10-25. Align the stated sample end date with the exact file version used in each analysis. The re-export in this audit includes bars through 2025-10-17 00:00.
