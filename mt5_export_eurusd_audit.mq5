#property strict
#property script_show_inputs

input string InpSymbol = "EURUSD";
input datetime InpFrom = D'2018.01.01 00:00';
input datetime InpTo = D'2025.10.17 00:00';
input string InpPrefix = "EURUSD_reexport_20261230";

bool ExportBars(const ENUM_TIMEFRAMES timeframe, const string suffix, const int digits)
{
   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   ResetLastError();
   int copied = CopyRates(InpSymbol, timeframe, InpFrom, InpTo, rates);
   for(int attempt = 0; copied <= 0 && attempt < 60; attempt++)
   {
      Sleep(1000);
      copied = CopyRates(InpSymbol, timeframe, InpFrom, InpTo, rates);
   }
   if(copied <= 0)
   {
      PrintFormat("CopyRates failed for %s %s; error=%d", InpSymbol, suffix, GetLastError());
      return false;
   }

   const string filename = InpPrefix + "_" + suffix + ".csv";
   const int handle = FileOpen(filename, FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, '\t');
   if(handle == INVALID_HANDLE)
   {
      PrintFormat("FileOpen failed for %s; error=%d", filename, GetLastError());
      return false;
   }

   FileWrite(handle, "datetime", "Open", "High", "Low", "Close");
   for(int i = 0; i < copied; i++)
      FileWrite(handle,
                TimeToString(rates[i].time, TIME_DATE | TIME_MINUTES),
                DoubleToString(rates[i].open, digits),
                DoubleToString(rates[i].high, digits),
                DoubleToString(rates[i].low, digits),
                DoubleToString(rates[i].close, digits));
   FileClose(handle);

   PrintFormat("Exported %s %s rows=%d first=%s last=%s file=Common\\Files\\%s",
               InpSymbol, suffix, copied,
               TimeToString(rates[0].time, TIME_DATE | TIME_MINUTES),
               TimeToString(rates[copied - 1].time, TIME_DATE | TIME_MINUTES),
               filename);
   return true;
}

void OnStart()
{
   if(!SymbolSelect(InpSymbol, true))
   {
      PrintFormat("SymbolSelect failed for %s; error=%d", InpSymbol, GetLastError());
      return;
   }

   long chart_mode = -1;
   long digits_long = 0;
   SymbolInfoInteger(InpSymbol, SYMBOL_CHART_MODE, chart_mode);
   SymbolInfoInteger(InpSymbol, SYMBOL_DIGITS, digits_long);
   const int digits = (int)digits_long;
   const string mode = chart_mode == SYMBOL_CHART_MODE_BID ? "BID" :
                       chart_mode == SYMBOL_CHART_MODE_LAST ? "LAST" : "UNKNOWN";

   const datetime server_time = TimeTradeServer();
   const datetime gmt_time = TimeGMT();
   const long offset_seconds = (long)(server_time - gmt_time);

   const string metadata_file = InpPrefix + "_metadata.txt";
   const int handle = FileOpen(metadata_file, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(handle != INVALID_HANDLE)
   {
      FileWriteString(handle, "symbol=" + InpSymbol + "\r\n");
      FileWriteString(handle, "account_server=" + AccountInfoString(ACCOUNT_SERVER) + "\r\n");
      FileWriteString(handle, "chart_mode=" + mode + "\r\n");
      FileWriteString(handle, "digits=" + IntegerToString(digits) + "\r\n");
      FileWriteString(handle, "platform_server_time=" + TimeToString(server_time, TIME_DATE | TIME_SECONDS) + "\r\n");
      FileWriteString(handle, "computer_gmt_time=" + TimeToString(gmt_time, TIME_DATE | TIME_SECONDS) + "\r\n");
      FileWriteString(handle, "observed_server_minus_gmt_seconds=" + IntegerToString((int)offset_seconds) + "\r\n");
      FileWriteString(handle, "requested_from=" + TimeToString(InpFrom, TIME_DATE | TIME_MINUTES) + "\r\n");
      FileWriteString(handle, "requested_to_inclusive=" + TimeToString(InpTo, TIME_DATE | TIME_MINUTES) + "\r\n");
      FileWriteString(handle, "note=Observed offset is current at export time; it does not establish historical offsets.\r\n");
      FileClose(handle);
   }
   else
      PrintFormat("Metadata FileOpen failed; error=%d", GetLastError());

   const bool h4_ok = ExportBars(PERIOD_H4, "H4", digits);
   const bool d1_ok = ExportBars(PERIOD_D1, "D1", digits);
   PrintFormat("EURUSD audit export complete: H4=%s D1=%s mode=%s server=%s",
               h4_ok ? "ok" : "failed", d1_ok ? "ok" : "failed", mode,
               AccountInfoString(ACCOUNT_SERVER));
}
