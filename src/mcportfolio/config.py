TICKERS = ["RY.TO", "BMO.TO", "ENB.TO", "CNQ.TO", "CNR.TO",
           "BCE.TO", "L.TO", "AEM.TO", "FTS.TO", "CSU.TO"]
START = "2014-01-01"
SPLIT_DATE = "2019-12-31"     # step 6: choose weights up to here, test after
LOOKBACK_YEARS = 5            # step 6b: years of history used for each yearly choice
RISK_FREE_RATE = 0.03         # placeholder; we'll set the real Canadian rate later
SEED = 42